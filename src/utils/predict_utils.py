"""
预测工具模块
提供DNA序列转录效率预测功能
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple, Any
from pathlib import Path
import json

from ..data.encoding import SequenceEncoder
from ..models.bilstm_model import TranscriptionPredictor


class SequencePredictor:
    """
    序列预测器
    负责DNA序列的转录效率预测
    """
    
    def __init__(self,
                 model_path: Optional[str] = None,
                 sequence_length: int = 1000,
                 encoding_type: str = 'onehot'):
        """
        初始化序列预测器
        
        Args:
            model_path: 预训练模型路径（可选）
            sequence_length: 序列长度
            encoding_type: 编码类型
        """
        self.sequence_length = sequence_length
        self.encoding_type = encoding_type
        self.model_path = model_path
        
        # 初始化编码器
        self.encoder = SequenceEncoder(encoding_type=encoding_type)
        
        # 加载模型（如果提供路径）
        self.predictor: Optional[TranscriptionPredictor] = None
        if model_path:
            self.load_model(model_path)
    
    def load_model(self, model_path: str) -> None:
        """
        加载预训练模型
        
        Args:
            model_path: 模型路径
        """
        print(f"加载模型: {model_path}")
        self.predictor = TranscriptionPredictor.load_model(model_path)
        print("模型加载完成!")
    
    def _validate_sequence(self, sequence: str) -> str:
        """
        验证和预处理DNA序列
        
        Args:
            sequence: DNA序列
        
        Returns:
            处理后的序列
        """
        # 转换为大写
        sequence = sequence.upper()
        
        # 验证字符
        valid_nucleotides = {'A', 'T', 'C', 'G', 'N'}
        for nt in sequence:
            if nt not in valid_nucleotides:
                raise ValueError(f"无效的核苷酸字符: {nt}。只允许 A, T, C, G, N")
        
        return sequence
    
    def _pad_or_truncate_sequence(self, sequence: str) -> str:
        """
        填充或截断序列到固定长度
        
        Args:
            sequence: 原始序列
        
        Returns:
            处理后的序列
        """
        if len(sequence) > self.sequence_length:
            # 截断
            print(f"警告: 序列长度 ({len(sequence)}) 超过最大长度 ({self.sequence_length})，将被截断")
            return sequence[:self.sequence_length]
        elif len(sequence) < self.sequence_length:
            # 填充（使用N）
            return sequence + 'N' * (self.sequence_length - len(sequence))
        else:
            return sequence
    
    def predict_single(self,
                       sequence: str,
                       return_attention: bool = False) -> Dict[str, Any]:
        """
        预测单个DNA序列的转录效率
        
        Args:
            sequence: DNA序列字符串
            return_attention: 是否返回注意力权重
        
        Returns:
            预测结果字典
        """
        if self.predictor is None:
            raise ValueError("模型未加载，请先调用 load_model()")
        
        # 验证和预处理序列
        sequence = self._validate_sequence(sequence)
        sequence = self._pad_or_truncate_sequence(sequence)
        
        # 编码序列
        encoded = self.encoder.encode(sequence)
        encoded = np.expand_dims(encoded, axis=0)  # 添加batch维度
        
        # 预测
        if return_attention:
            prediction, attention_weights = self.predictor.predict_with_attention(encoded)
            attention_weights = attention_weights[0]  # 取第一个样本
        else:
            prediction = self.predictor.predict(encoded)
            attention_weights = None
        
        result = {
            'input_sequence': sequence,
            'original_length': len(sequence),
            'predicted_transcription_efficiency': float(prediction[0]),
            'encoding_type': self.encoding_type
        }
        
        if attention_weights is not None:
            result['attention_weights'] = attention_weights.tolist()
        
        return result
    
    def predict_batch(self,
                      sequences: List[str],
                      sequence_names: Optional[List[str]] = None,
                      return_attention: bool = False) -> pd.DataFrame:
        """
        批量预测DNA序列的转录效率
        
        Args:
            sequences: DNA序列列表
            sequence_names: 序列名称列表（可选）
            return_attention: 是否返回注意力权重
        
        Returns:
            包含预测结果的DataFrame
        """
        if self.predictor is None:
            raise ValueError("模型未加载，请先调用 load_model()")
        
        # 预处理序列
        processed_sequences = []
        original_lengths = []
        
        for seq in sequences:
            seq = self._validate_sequence(seq)
            original_lengths.append(len(seq))
            seq = self._pad_or_truncate_sequence(seq)
            processed_sequences.append(seq)
        
        # 批量编码
        encoded = self.encoder.encode_batch(
            processed_sequences,
            padding=True,
            max_len=self.sequence_length
        )
        
        # 批量预测
        if return_attention:
            predictions, attention_weights = self.predictor.predict_with_attention(encoded)
            attention_weights_list = [aw.tolist() for aw in attention_weights]
        else:
            predictions = self.predictor.predict(encoded)
            attention_weights_list = None
        
        # 构建结果DataFrame
        results_data = {
            'sequence': processed_sequences,
            'original_length': original_lengths,
            'predicted_transcription_efficiency': predictions
        }
        
        if sequence_names:
            if len(sequence_names) != len(sequences):
                print("警告: 序列名称数量与序列数量不匹配")
            else:
                results_data['sequence_name'] = sequence_names
        
        if attention_weights_list:
            results_data['attention_weights'] = attention_weights_list
        
        return pd.DataFrame(results_data)
    
    def predict_from_fasta(self,
                           fasta_file: str,
                           return_attention: bool = False) -> pd.DataFrame:
        """
        从FASTA文件预测转录效率
        
        Args:
            fasta_file: FASTA文件路径
            return_attention: 是否返回注意力权重
        
        Returns:
            包含预测结果的DataFrame
        """
        try:
            from Bio import SeqIO
        except ImportError:
            raise ImportError("需要安装Biopython来处理FASTA文件: pip install biopython")
        
        sequences = []
        sequence_names = []
        
        for record in SeqIO.parse(fasta_file, 'fasta'):
            sequences.append(str(record.seq))
            sequence_names.append(record.id)
        
        return self.predict_batch(
            sequences=sequences,
            sequence_names=sequence_names,
            return_attention=return_attention
        )
    
    def predict_from_csv(self,
                         csv_file: str,
                         sequence_column: str = 'sequence',
                         name_column: Optional[str] = None,
                         return_attention: bool = False) -> pd.DataFrame:
        """
        从CSV文件预测转录效率
        
        Args:
            csv_file: CSV文件路径
            sequence_column: 序列列名
            name_column: 名称列名（可选）
            return_attention: 是否返回注意力权重
        
        Returns:
            包含预测结果的DataFrame
        """
        df = pd.read_csv(csv_file)
        
        if sequence_column not in df.columns:
            raise ValueError(f"CSV文件中未找到列: {sequence_column}")
        
        sequences = df[sequence_column].tolist()
        
        sequence_names = None
        if name_column and name_column in df.columns:
            sequence_names = df[name_column].tolist()
        
        results_df = self.predict_batch(
            sequences=sequences,
            sequence_names=sequence_names,
            return_attention=return_attention
        )
        
        # 合并原始数据
        for col in df.columns:
            if col not in results_df.columns:
                results_df[col] = df[col].values
        
        return results_df
    
    def save_predictions(self,
                         results_df: pd.DataFrame,
                         output_file: str,
                         format: str = 'csv') -> None:
        """
        保存预测结果
        
        Args:
            results_df: 预测结果DataFrame
            output_file: 输出文件路径
            format: 输出格式，'csv' 或 'json'
        """
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == 'csv':
            # 对于CSV，移除注意力权重列（因为是列表）
            if 'attention_weights' in results_df.columns:
                df_for_csv = results_df.drop(columns=['attention_weights'])
                df_for_csv.to_csv(output_path, index=False)
            else:
                results_df.to_csv(output_path, index=False)
        elif format == 'json':
            # 对于JSON，可以保留所有数据
            results = results_df.to_dict(orient='records')
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
        else:
            raise ValueError(f"不支持的输出格式: {format}")
        
        print(f"预测结果已保存到: {output_path}")
    
    def analyze_prediction_distribution(self,
                                         results_df: pd.DataFrame,
                                         bins: int = 20) -> Dict:
        """
        分析预测结果的分布
        
        Args:
            results_df: 预测结果DataFrame
            bins: 分箱数量
        
        Returns:
            分布统计字典
        """
        predictions = results_df['predicted_transcription_efficiency'].values
        
        stats = {
            'count': len(predictions),
            'mean': float(np.mean(predictions)),
            'std': float(np.std(predictions)),
            'min': float(np.min(predictions)),
            'max': float(np.max(predictions)),
            'median': float(np.median(predictions)),
            'quantiles': {
                'q25': float(np.percentile(predictions, 25)),
                'q50': float(np.percentile(predictions, 50)),
                'q75': float(np.percentile(predictions, 75))
            }
        }
        
        # 计算直方图
        hist, bin_edges = np.histogram(predictions, bins=bins, range=(0, 1))
        stats['histogram'] = {
            'counts': hist.tolist(),
            'bin_edges': bin_edges.tolist()
        }
        
        return stats


def quick_predict(sequence: str,
                  model_path: str,
                  sequence_length: int = 1000,
                  encoding_type: str = 'onehot') -> float:
    """
    快速预测单个序列的转录效率
    
    Args:
        sequence: DNA序列
        model_path: 模型路径
        sequence_length: 序列长度
        encoding_type: 编码类型
    
    Returns:
        预测的转录效率
    """
    predictor = SequencePredictor(
        model_path=model_path,
        sequence_length=sequence_length,
        encoding_type=encoding_type
    )
    
    result = predictor.predict_single(sequence)
    return result['predicted_transcription_efficiency']
