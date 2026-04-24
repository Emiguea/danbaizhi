"""
特征重要性分析模块
提供基于注意力权重、梯度、扰动等方法的序列特征重要性分析
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple, Any
from pathlib import Path
import json
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter

from ..data.encoding import SequenceEncoder
from ..models.bilstm_model import TranscriptionPredictor


class FeatureImportanceAnalyzer:
    """
    特征重要性分析器
    """
    
    def __init__(self,
                 model_path: Optional[str] = None,
                 sequence_length: int = 1000,
                 encoding_type: str = 'onehot'):
        """
        初始化特征重要性分析器
        
        Args:
            model_path: 预训练模型路径
            sequence_length: 序列长度
            encoding_type: 编码类型
        """
        self.sequence_length = sequence_length
        self.encoding_type = encoding_type
        self.model_path = model_path
        
        self.encoder = SequenceEncoder(encoding_type=encoding_type)
        self.predictor: Optional[TranscriptionPredictor] = None
        
        if model_path:
            self.load_model(model_path)
        
        # 已知的酵母调控元件基序
        self.known_motifs = {
            'TATA_box': 'TATAAA',
            'CAAT_box': 'CCAAT',
            'GC_box': 'GGGCGG',
            'TATA_like': 'TATAAT',
            'Inr_element': 'YYANWYY'  # 需要特殊处理
        }
    
    def load_model(self, model_path: str) -> None:
        """
        加载预训练模型
        
        Args:
            model_path: 模型路径
        """
        print(f"加载模型: {model_path}")
        self.predictor = TranscriptionPredictor.load_model(model_path)
        print("模型加载完成!")
    
    def analyze_attention_weights(self,
                                   sequence: str,
                                   window_size: int = 50,
                                   step: int = 10) -> Dict[str, Any]:
        """
        基于注意力权重分析序列特征重要性
        
        Args:
            sequence: DNA序列
            window_size: 滑动窗口大小
            step: 滑动步长
        
        Returns:
            分析结果字典
        """
        if self.predictor is None:
            raise ValueError("模型未加载")
        
        # 预测并获取注意力权重
        sequence = sequence.upper()
        if len(sequence) < self.sequence_length:
            sequence = sequence + 'N' * (self.sequence_length - len(sequence))
        else:
            sequence = sequence[:self.sequence_length]
        
        encoded = self.encoder.encode(sequence)
        encoded = np.expand_dims(encoded, axis=0)
        
        prediction, attention_weights = self.predictor.predict_with_attention(encoded)
        attention_weights = attention_weights[0]  # 取第一个样本
        
        # 计算基于窗口的重要性
        window_importance = []
        window_positions = []
        window_sequences = []
        
        for i in range(0, len(sequence) - window_size + 1, step):
            window_weights = attention_weights[i:i + window_size]
            avg_importance = np.mean(window_weights)
            window_importance.append(avg_importance)
            window_positions.append(i)
            window_sequences.append(sequence[i:i + window_size])
        
        # 找到最重要的区域
        importance_array = np.array(window_importance)
        sorted_indices = np.argsort(importance_array)[::-1]
        
        top_regions = []
        for idx in sorted_indices[:10]:  # 取前10个最重要的区域
            top_regions.append({
                'position': window_positions[idx],
                'sequence': window_sequences[idx],
                'importance': float(window_importance[idx]),
                'window_size': window_size
            })
        
        # 统计每个核苷酸的平均注意力权重
        nucleotide_importance = defaultdict(list)
        for i, (nt, weight) in enumerate(zip(sequence, attention_weights)):
            if nt in ['A', 'T', 'C', 'G']:
                nucleotide_importance[nt].append(weight)
        
        nucleotide_stats = {}
        for nt in ['A', 'T', 'C', 'G']:
            if nt in nucleotide_importance and len(nucleotide_importance[nt]) > 0:
                nucleotide_stats[nt] = {
                    'mean_importance': float(np.mean(nucleotide_importance[nt])),
                    'std_importance': float(np.std(nucleotide_importance[nt])),
                    'count': len(nucleotide_importance[nt])
                }
        
        return {
            'sequence': sequence,
            'predicted_transcription_efficiency': float(prediction[0]),
            'attention_weights': attention_weights.tolist(),
            'window_importance': window_importance,
            'window_positions': window_positions,
            'top_important_regions': top_regions,
            'nucleotide_importance': nucleotide_stats,
            'analysis_method': 'attention_weights'
        }
    
    def analyze_gradient_importance(self,
                                     sequence: str,
                                     normalize: bool = True) -> Dict[str, Any]:
        """
        基于梯度分析特征重要性（敏感性分析）
        
        Args:
            sequence: DNA序列
            normalize: 是否归一化
        
        Returns:
            分析结果字典
        """
        if self.predictor is None:
            raise ValueError("模型未加载")
        
        import tensorflow as tf
        
        sequence = sequence.upper()
        if len(sequence) < self.sequence_length:
            sequence = sequence + 'N' * (self.sequence_length - len(sequence))
        else:
            sequence = sequence[:self.sequence_length]
        
        encoded = self.encoder.encode(sequence)
        encoded = np.expand_dims(encoded, axis=0)
        
        # 转换为TensorFlow变量以计算梯度
        x = tf.Variable(encoded, dtype=tf.float32)
        
        # 前向传播并计算梯度
        with tf.GradientTape() as tape:
            tape.watch(x)
            prediction = self.predictor.model(x, training=False)
        
        # 计算梯度
        gradients = tape.gradient(prediction, x)
        gradients = gradients.numpy()[0]  # 移除batch维度
        
        # 计算每个位置的重要性（梯度的L2范数）
        if len(gradients.shape) == 2:
            # One-hot编码，形状 (sequence_length, 4)
            position_importance = np.linalg.norm(gradients, axis=1)
        else:
            # 整数编码，形状 (sequence_length,)
            position_importance = np.abs(gradients)
        
        # 归一化
        if normalize:
            max_importance = np.max(position_importance)
            if max_importance > 0:
                position_importance = position_importance / max_importance
        
        # 找到最重要的位置
        sorted_indices = np.argsort(position_importance)[::-1]
        top_positions = []
        for idx in sorted_indices[:20]:
            top_positions.append({
                'position': int(idx),
                'nucleotide': sequence[idx],
                'importance': float(position_importance[idx])
            })
        
        return {
            'sequence': sequence,
            'predicted_transcription_efficiency': float(prediction.numpy()[0, 0]),
            'gradient_importance': position_importance.tolist(),
            'top_important_positions': top_positions,
            'analysis_method': 'gradient_sensitivity'
        }
    
    def analyze_motif_importance(self,
                                  sequence: str,
                                  motifs: Optional[Dict[str, str]] = None,
                                  window_size: int = 50) -> Dict[str, Any]:
        """
        分析已知调控基序的重要性
        
        Args:
            sequence: DNA序列
            motifs: 基序字典，格式为 {motif_name: motif_sequence}
            window_size: 窗口大小
        
        Returns:
            分析结果字典
        """
        if self.predictor is None:
            raise ValueError("模型未加载")
        
        sequence = sequence.upper()
        
        # 使用默认基序
        if motifs is None:
            motifs = self.known_motifs
        
        # 首先获取注意力权重
        attention_result = self.analyze_attention_weights(sequence, window_size=window_size)
        attention_weights = np.array(attention_result['attention_weights'])
        
        motif_analysis = {}
        
        for motif_name, motif_seq in motifs.items():
            # 查找基序在序列中的所有出现位置
            positions = []
            motif_len = len(motif_seq)
            
            for i in range(len(sequence) - motif_len + 1):
                if sequence[i:i + motif_len] == motif_seq:
                    positions.append(i)
            
            if positions:
                # 计算基序区域的平均注意力权重
                motif_attention_scores = []
                for pos in positions:
                    # 获取基序及其周围区域的注意力权重
                    start = max(0, pos - 10)
                    end = min(len(sequence), pos + motif_len + 10)
                    region_attention = attention_weights[start:end]
                    motif_attention_scores.append({
                        'position': pos,
                        'sequence': sequence[pos:pos + motif_len],
                        'avg_attention': float(np.mean(attention_weights[pos:pos + motif_len])),
                        'region_avg_attention': float(np.mean(region_attention))
                    })
                
                motif_analysis[motif_name] = {
                    'motif_sequence': motif_seq,
                    'occurrences': len(positions),
                    'positions': positions,
                    'attention_scores': motif_attention_scores,
                    'avg_motif_attention': float(np.mean([s['avg_attention'] for s in motif_attention_scores]))
                }
            else:
                motif_analysis[motif_name] = {
                    'motif_sequence': motif_seq,
                    'occurrences': 0,
                    'positions': [],
                    'attention_scores': [],
                    'avg_motif_attention': 0.0
                }
        
        return {
            'sequence': sequence,
            'motif_analysis': motif_analysis,
            'analysis_method': 'motif_importance'
        }
    
    def analyze_combined_importance(self,
                                     sequence: str,
                                     window_size: int = 50) -> Dict[str, Any]:
        """
        综合多种方法的特征重要性分析
        
        Args:
            sequence: DNA序列
            window_size: 窗口大小
        
        Returns:
            综合分析结果
        """
        # 获取各种分析结果
        attention_result = self.analyze_attention_weights(sequence, window_size=window_size)
        gradient_result = self.analyze_gradient_importance(sequence)
        
        # 合并注意力权重和梯度重要性
        attention_weights = np.array(attention_result['attention_weights'])
        gradient_importance = np.array(gradient_result['gradient_importance'])
        
        # 标准化两种重要性度量
        def normalize(arr):
            arr = arr - np.min(arr)
            max_val = np.max(arr)
            if max_val > 0:
                return arr / max_val
            return arr
        
        norm_attention = normalize(attention_weights)
        norm_gradient = normalize(gradient_importance)
        
        # 计算综合重要性（加权平均）
        combined_importance = 0.6 * norm_attention + 0.4 * norm_gradient
        
        # 找到最重要的区域
        window_importance = []
        for i in range(0, len(sequence) - window_size + 1, 10):
            window_combined = np.mean(combined_importance[i:i + window_size])
            window_importance.append({
                'position': i,
                'sequence': sequence[i:i + window_size],
                'combined_importance': float(window_combined),
                'attention_importance': float(np.mean(norm_attention[i:i + window_size])),
                'gradient_importance': float(np.mean(norm_gradient[i:i + window_size]))
            })
        
        # 按综合重要性排序
        window_importance.sort(key=lambda x: x['combined_importance'], reverse=True)
        
        return {
            'sequence': sequence,
            'predicted_transcription_efficiency': attention_result['predicted_transcription_efficiency'],
            'combined_importance': combined_importance.tolist(),
            'attention_importance': norm_attention.tolist(),
            'gradient_importance': norm_gradient.tolist(),
            'top_important_regions': window_importance[:10],
            'analysis_method': 'combined_attention_gradient'
        }
    
    def plot_importance(self,
                        analysis_result: Dict,
                        save_path: Optional[str] = None,
                        show_top_n: int = 10) -> plt.Figure:
        """
        绘制特征重要性图
        
        Args:
            analysis_result: 分析结果字典
            save_path: 保存路径
            show_top_n: 显示前N个重要区域
        
        Returns:
            matplotlib Figure对象
        """
        import matplotlib.pyplot as plt
        import numpy as np
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. 注意力权重分布图
        ax = axes[0, 0]
        if 'attention_weights' in analysis_result:
            attention_weights = np.array(analysis_result['attention_weights'])
            positions = np.arange(len(attention_weights))
            
            ax.plot(positions, attention_weights, color='blue', linewidth=0.8, alpha=0.7)
            ax.fill_between(positions, attention_weights, alpha=0.3, color='blue')
            ax.set_xlabel('Sequence Position', fontsize=11)
            ax.set_ylabel('Attention Weight', fontsize=11)
            ax.set_title('Attention Weight Distribution', fontsize=13)
            ax.grid(True, alpha=0.3)
        
        # 2. 梯度重要性图
        ax = axes[0, 1]
        if 'gradient_importance' in analysis_result:
            gradient_importance = np.array(analysis_result['gradient_importance'])
            positions = np.arange(len(gradient_importance))
            
            ax.plot(positions, gradient_importance, color='red', linewidth=0.8, alpha=0.7)
            ax.fill_between(positions, gradient_importance, alpha=0.3, color='red')
            ax.set_xlabel('Sequence Position', fontsize=11)
            ax.set_ylabel('Gradient Importance', fontsize=11)
            ax.set_title('Gradient Sensitivity Map', fontsize=13)
            ax.grid(True, alpha=0.3)
        
        # 3. 综合重要性图
        ax = axes[1, 0]
        if 'combined_importance' in analysis_result:
            combined = np.array(analysis_result['combined_importance'])
            attention = np.array(analysis_result['attention_importance'])
            gradient = np.array(analysis_result['gradient_importance'])
            positions = np.arange(len(combined))
            
            ax.plot(positions, attention, color='blue', linewidth=1, alpha=0.5, label='Attention')
            ax.plot(positions, gradient, color='red', linewidth=1, alpha=0.5, label='Gradient')
            ax.plot(positions, combined, color='green', linewidth=2, label='Combined')
            ax.set_xlabel('Sequence Position', fontsize=11)
            ax.set_ylabel('Normalized Importance', fontsize=11)
            ax.set_title('Combined Feature Importance', fontsize=13)
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
        
        # 4. 最重要区域条形图
        ax = axes[1, 1]
        if 'top_important_regions' in analysis_result:
            top_regions = analysis_result['top_important_regions'][:show_top_n]
            if top_regions:
                # 提取数据
                labels = [f"Pos {r['position']}\n{r['sequence'][:10]}..." if 'sequence' in r else f"Pos {r['position']}" for r in top_regions]
                importances = [r.get('combined_importance', r.get('importance', 0)) for r in top_regions]
                
                y_pos = np.arange(len(labels))
                colors = plt.cm.Reds(np.linspace(0.3, 0.8, len(labels)))
                
                ax.barh(y_pos, importances, color=colors)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(labels, fontsize=9)
                ax.invert_yaxis()
                ax.set_xlabel('Importance Score', fontsize=11)
                ax.set_title(f'Top {show_top_n} Important Regions', fontsize=13)
                ax.grid(True, alpha=0.3, axis='x')
        
        plt.suptitle(f"Sequence Feature Importance Analysis\n"
                    f"Predicted Transcription Efficiency: {analysis_result.get('predicted_transcription_efficiency', 'N/A'):.4f}",
                    fontsize=14, y=1.02)
        
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"重要性分析图已保存到: {save_path}")
        
        return fig
    
    def save_analysis_report(self,
                              analysis_result: Dict,
                              output_path: str) -> None:
        """
        保存分析报告
        
        Args:
            analysis_result: 分析结果
            output_path: 输出路径
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 转换为可序列化的格式
        def convert_to_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            return obj
        
        serializable_result = convert_to_serializable(analysis_result)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_result, f, indent=2, ensure_ascii=False)
        
        print(f"分析报告已保存到: {output_path}")


def analyze_sequence_features(sequence: str,
                               model_path: str,
                               output_dir: str = './outputs/analysis') -> Dict:
    """
    便捷函数：分析单个序列的特征重要性
    
    Args:
        sequence: DNA序列
        model_path: 模型路径
        output_dir: 输出目录
    
    Returns:
        综合分析结果
    """
    analyzer = FeatureImportanceAnalyzer(model_path=model_path)
    
    # 综合分析
    result = analyzer.analyze_combined_importance(sequence)
    
    # 基序分析
    motif_result = analyzer.analyze_motif_importance(sequence)
    result['motif_analysis'] = motif_result['motif_analysis']
    
    # 保存报告
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    analyzer.save_analysis_report(result, output_dir / 'feature_importance_report.json')
    analyzer.plot_importance(result, save_path=output_dir / 'feature_importance_plot.png')
    
    return result
