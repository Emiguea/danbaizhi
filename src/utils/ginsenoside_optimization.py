"""
人参皂苷合成路径优化设计模块
基于转录预测模型优化人参皂苷生物合成路径
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple, Any
from pathlib import Path
import json
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass
from enum import Enum
from collections import defaultdict

from .predict_utils import SequencePredictor
from .feature_analysis import FeatureImportanceAnalyzer


class EnzymeType(Enum):
    """
    人参皂苷合成路径中的酶类型
    """
    HMGR = "3-羟基-3-甲基戊二酰辅酶A还原酶"
    FPS = "法尼基焦磷酸合酶"
    SS = "角鲨烯合酶"
    SE = "角鲨烯环氧酶"
    OSC = "环氧角鲨烯环化酶"
    CYP450 = "细胞色素P450"
    UGT = "UDP-糖基转移酶"


@dataclass
class PathwayEnzyme:
    """
    合成路径中的酶
    """
    name: str
    enzyme_type: EnzymeType
    gene_sequence: str
    gene_name: str
    description: str = ""
    predicted_expression: Optional[float] = None
    importance_score: Optional[float] = None
    critical_regions: Optional[List[Dict]] = None


@dataclass
class OptimizationSuggestion:
    """
    优化建议
    """
    target_enzyme: str
    suggestion_type: str  # 'promoter_optimization', 'codon_optimization', 'gene_dosage', etc.
    description: str
    expected_improvement: float
    priority: int  # 1-5, 1最高
    implementation_notes: str = ""


class GinsenosidePathwayOptimizer:
    """
    人参皂苷合成路径优化器
    """
    
    def __init__(self,
                 model_path: Optional[str] = None,
                 sequence_length: int = 1000):
        """
        初始化人参皂苷路径优化器
        
        Args:
            model_path: 预训练转录预测模型路径
            sequence_length: 序列长度
        """
        self.model_path = model_path
        self.sequence_length = sequence_length
        
        # 初始化预测器和分析器
        self.predictor: Optional[SequencePredictor] = None
        self.analyzer: Optional[FeatureImportanceAnalyzer] = None
        
        if model_path:
            self.load_model(model_path)
        
        # 人参皂苷合成路径定义
        self.pathway_enzymes: Dict[str, PathwayEnzyme] = {}
        self._initialize_pathway()
        
        # 已知的强启动子元件
        self.strong_promoter_elements = {
            'TATA_box_variant': [
                'TATAAA',  # 经典TATA盒
                'TATAAT',  # 变体
                'TATATA',  # 变体
            ],
            'CAAT_box': [
                'CCAAT',
                'CAAT',
            ],
            'GC_box': [
                'GGGCGG',
                'CCGCCC',
            ],
            'enhancer_elements': [
                'GATAAG',  # GATA元件
                'CACGTG',  # E-box
                'TGACGT',  # ABRE
            ]
        }
    
    def load_model(self, model_path: str) -> None:
        """
        加载预训练模型
        
        Args:
            model_path: 模型路径
        """
        print(f"加载转录预测模型: {model_path}")
        self.predictor = SequencePredictor(
            model_path=model_path,
            sequence_length=self.sequence_length
        )
        self.analyzer = FeatureImportanceAnalyzer(
            model_path=model_path,
            sequence_length=self.sequence_length
        )
        print("模型加载完成!")
    
    def _initialize_pathway(self) -> None:
        """
        初始化人参皂苷合成路径
        基于MEP和MVA路径，以及下游修饰酶
        """
        # MVA路径（细胞质）
        mva_pathway = [
            {
                'name': 'HMGR',
                'type': EnzymeType.HMGR,
                'gene_name': 'PgHMGR1',
                'description': '3-羟基-3-甲基戊二酰辅酶A还原酶 - MVA路径关键限速酶',
                'sequence': self._generate_sample_sequence('HMGR')
            },
            {
                'name': 'FPS',
                'type': EnzymeType.FPS,
                'gene_name': 'PgFPS',
                'description': '法尼基焦磷酸合酶 - 催化异戊烯焦磷酸生成法尼基焦磷酸',
                'sequence': self._generate_sample_sequence('FPS')
            }
        ]
        
        # 三萜骨架合成
        triterpene_pathway = [
            {
                'name': 'SS',
                'type': EnzymeType.SS,
                'gene_name': 'PgSS1',
                'description': '角鲨烯合酶 - 催化两分子法尼基焦磷酸生成角鲨烯',
                'sequence': self._generate_sample_sequence('SS')
            },
            {
                'name': 'SE',
                'type': EnzymeType.SE,
                'gene_name': 'PgSE1',
                'description': '角鲨烯环氧酶 - 催化角鲨烯生成2,3-环氧角鲨烯',
                'sequence': self._generate_sample_sequence('SE')
            },
            {
                'name': 'DS',
                'type': EnzymeType.OSC,
                'gene_name': 'PgDS',
                'description': '达玛烯二醇合酶 - 环氧角鲨烯环化生成达玛烯二醇',
                'sequence': self._generate_sample_sequence('DS')
            }
        ]
        
        # 修饰酶（细胞色素P450和糖基转移酶）
        modification_enzymes = [
            {
                'name': 'CYP716A47',
                'type': EnzymeType.CYP450,
                'gene_name': 'CYP716A47',
                'description': '原人参二醇合成酶 - 催化达玛烯二醇C-12位羟基化',
                'sequence': self._generate_sample_sequence('CYP716')
            },
            {
                'name': 'CYP716A53v2',
                'type': EnzymeType.CYP450,
                'gene_name': 'CYP716A53v2',
                'description': '原人参三醇合成酶 - 催化原人参二醇C-6位羟基化',
                'sequence': self._generate_sample_sequence('CYP716_v2')
            },
            {
                'name': 'UGT71A27',
                'type': EnzymeType.UGT,
                'gene_name': 'UGT71A27',
                'description': 'UDP-糖基转移酶 - 催化C-3位糖基化',
                'sequence': self._generate_sample_sequence('UGT')
            },
            {
                'name': 'UGT74AE2',
                'type': EnzymeType.UGT,
                'gene_name': 'UGT74AE2',
                'description': 'UDP-糖基转移酶 - 催化C-20位糖基化',
                'sequence': self._generate_sample_sequence('UGT2')
            }
        ]
        
        # 添加所有酶
        all_enzymes = mva_pathway + triterpene_pathway + modification_enzymes
        
        for enzyme_info in all_enzymes:
            enzyme = PathwayEnzyme(
                name=enzyme_info['name'],
                enzyme_type=enzyme_info['type'],
                gene_sequence=enzyme_info['sequence'],
                gene_name=enzyme_info['gene_name'],
                description=enzyme_info['description']
            )
            self.pathway_enzymes[enzyme.name] = enzyme
        
        print(f"初始化人参皂苷合成路径，包含 {len(self.pathway_enzymes)} 个关键酶")
    
    def _generate_sample_sequence(self, prefix: str, length: int = 500) -> str:
        """
        生成示例DNA序列（用于演示）
        
        Args:
            prefix: 序列前缀标识
            length: 序列长度
        
        Returns:
            DNA序列字符串
        """
        np.random.seed(hash(prefix) % 4294967295)
        nucleotides = ['A', 'T', 'C', 'G']
        
        # 生成基础序列
        sequence = ''.join(np.random.choice(nucleotides, length - 50))
        
        # 在启动子区域添加一些调控元件
        # TATA盒 (位置 ~25-30)
        tata_pos = 25
        sequence = sequence[:tata_pos] + 'TATAAA' + sequence[tata_pos + 6:]
        
        # CAAT盒 (位置 ~60-70)
        caat_pos = 65
        sequence = sequence[:caat_pos] + 'CCAAT' + sequence[caat_pos + 5:]
        
        # 确保长度正确
        if len(sequence) > length:
            sequence = sequence[:length]
        elif len(sequence) < length:
            sequence += ''.join(np.random.choice(nucleotides, length - len(sequence)))
        
        return sequence
    
    def analyze_pathway_enzymes(self) -> pd.DataFrame:
        """
        分析路径中所有酶的转录效率
        
        Returns:
            包含分析结果的DataFrame
        """
        if self.predictor is None:
            raise ValueError("模型未加载，请先调用 load_model()")
        
        print("分析人参皂苷合成路径中各酶的转录效率...")
        
        results = []
        
        for enzyme_name, enzyme in self.pathway_enzymes.items():
            print(f"  分析 {enzyme_name} ({enzyme.gene_name})...")
            
            # 预测转录效率
            prediction = self.predictor.predict_single(enzyme.gene_sequence)
            enzyme.predicted_expression = prediction['predicted_transcription_efficiency']
            
            # 特征重要性分析
            if self.analyzer:
                importance = self.analyzer.analyze_combined_importance(enzyme.gene_sequence)
                enzyme.importance_score = float(np.mean(importance['combined_importance']))
                enzyme.critical_regions = importance['top_important_regions'][:3]
            
            results.append({
                'enzyme_name': enzyme.name,
                'gene_name': enzyme.gene_name,
                'enzyme_type': enzyme.enzyme_type.value,
                'predicted_expression': enzyme.predicted_expression,
                'importance_score': enzyme.importance_score,
                'description': enzyme.description
            })
        
        # 创建DataFrame并按表达量排序
        df = pd.DataFrame(results)
        df = df.sort_values('predicted_expression', ascending=False).reset_index(drop=True)
        
        print("\n路径酶转录效率分析完成:")
        print(df.to_string())
        
        return df
    
    def identify_bottlenecks(self,
                              expression_threshold: float = 0.3,
                              importance_threshold: float = 0.5) -> List[Dict]:
        """
        识别合成路径中的瓶颈酶
        
        Args:
            expression_threshold: 表达量阈值，低于此值视为潜在瓶颈
            importance_threshold: 重要性阈值
        
        Returns:
            瓶颈酶列表
        """
        if not hasattr(self.pathway_enzymes[list(self.pathway_enzymes.keys())[0]], 'predicted_expression'):
            self.analyze_pathway_enzymes()
        
        print(f"\n识别合成路径瓶颈 (表达量阈值: {expression_threshold})...")
        
        bottlenecks = []
        
        for enzyme_name, enzyme in self.pathway_enzymes.items():
            is_bottleneck = False
            bottleneck_reasons = []
            
            # 检查表达量是否过低
            if enzyme.predicted_expression < expression_threshold:
                is_bottleneck = True
                bottleneck_reasons.append(f"预测表达量过低 ({enzyme.predicted_expression:.4f} < {expression_threshold})")
            
            # 检查是否是路径中的关键酶（基于生物学知识）
            key_enzymes = ['HMGR', 'SS', 'SE', 'DS', 'CYP716A47']
            if enzyme_name in key_enzymes:
                bottleneck_reasons.append("路径关键限速酶")
                if enzyme.predicted_expression < 0.5:
                    is_bottleneck = True
            
            if is_bottleneck or len(bottleneck_reasons) > 0:
                bottlenecks.append({
                    'enzyme_name': enzyme.name,
                    'gene_name': enzyme.gene_name,
                    'enzyme_type': enzyme.enzyme_type.value,
                    'predicted_expression': enzyme.predicted_expression,
                    'is_confirmed_bottleneck': is_bottleneck,
                    'bottleneck_reasons': bottleneck_reasons,
                    'critical_regions': enzyme.critical_regions
                })
        
        # 按严重程度排序
        bottlenecks.sort(key=lambda x: (
            not x['is_confirmed_bottleneck'],
            x['predicted_expression']
        ))
        
        if bottlenecks:
            print(f"发现 {len([b for b in bottlenecks if b['is_confirmed_bottleneck']])} 个确认的瓶颈酶:")
            for b in bottlenecks:
                status = "✓ 确认瓶颈" if b['is_confirmed_bottleneck'] else "△ 潜在瓶颈"
                print(f"  {status}: {b['enzyme_name']} (表达量: {b['predicted_expression']:.4f})")
                for reason in b['bottleneck_reasons']:
                    print(f"    - {reason}")
        else:
            print("未发现明显的瓶颈酶")
        
        return bottlenecks
    
    def generate_optimization_suggestions(self,
                                           bottlenecks: Optional[List[Dict]] = None) -> List[OptimizationSuggestion]:
        """
        生成路径优化建议
        
        Args:
            bottlenecks: 瓶颈酶列表（可选，不提供则自动识别）
        
        Returns:
            优化建议列表
        """
        if bottlenecks is None:
            bottlenecks = self.identify_bottlenecks()
        
        print("\n生成路径优化建议...")
        
        suggestions = []
        
        for bottleneck in bottlenecks:
            enzyme_name = bottleneck['enzyme_name']
            predicted_expression = bottleneck['predicted_expression']
            
            # 1. 启动子优化建议
            if predicted_expression < 0.4:
                suggestions.append(OptimizationSuggestion(
                    target_enzyme=enzyme_name,
                    suggestion_type='promoter_optimization',
                    description=f"优化 {enzyme_name} 的启动子区域，预测表达量当前为 {predicted_expression:.4f}",
                    expected_improvement=1.5 - predicted_expression,  # 预期提升
                    priority=1 if bottleneck['is_confirmed_bottleneck'] else 2,
                    implementation_notes="建议在转录起始位点上游插入强TATA盒(TATAAA)和CAAT盒(CCAAT)元件"
                ))
            
            # 2. 基因剂量建议
            if bottleneck['is_confirmed_bottleneck']:
                suggestions.append(OptimizationSuggestion(
                    target_enzyme=enzyme_name,
                    suggestion_type='gene_dosage',
                    description=f"增加 {enzyme_name} 的基因拷贝数",
                    expected_improvement=0.3,
                    priority=2,
                    implementation_notes="考虑使用多拷贝载体或整合多个基因拷贝到基因组"
                ))
            
            # 3. 密码子优化
            if predicted_expression < 0.5:
                suggestions.append(OptimizationSuggestion(
                    target_enzyme=enzyme_name,
                    suggestion_type='codon_optimization',
                    description=f"对 {enzyme_name} 进行密码子优化以适应表达宿主",
                    expected_improvement=0.2,
                    priority=3,
                    implementation_notes="根据表达宿主（如酿酒酵母）的密码子偏好性优化编码区"
                ))
            
            # 4. 增强子工程
            if bottleneck['critical_regions']:
                suggestions.append(OptimizationSuggestion(
                    target_enzyme=enzyme_name,
                    suggestion_type='enhancer_engineering',
                    description=f"在 {enzyme_name} 的关键调控区域引入增强子元件",
                    expected_improvement=0.25,
                    priority=2 if bottleneck['is_confirmed_bottleneck'] else 3,
                    implementation_notes=f"关键区域: {', '.join([f'位置{r[\"position\"]}' for r in bottleneck['critical_regions']])}"
                ))
        
        # 按优先级排序
        suggestions.sort(key=lambda x: (x.priority, -x.expected_improvement))
        
        print(f"生成了 {len(suggestions)} 条优化建议:")
        for i, s in enumerate(suggestions, 1):
            priority_str = "高" if s.priority == 1 else "中" if s.priority == 2 else "低"
            print(f"  {i}. [{priority_str}] {s.target_enzyme} - {s.suggestion_type}")
            print(f"     {s.description}")
            print(f"     预期提升: {s.expected_improvement:.2f}")
        
        return suggestions
    
    def design_optimized_promoter(self,
                                   enzyme_name: str,
                                   base_sequence: Optional[str] = None,
                                   include_enhancers: bool = True) -> Dict[str, Any]:
        """
        设计优化的启动子序列
        
        Args:
            enzyme_name: 目标酶名称
            base_sequence: 基础序列（可选）
            include_enhancers: 是否包含增强子元件
        
        Returns:
            设计结果字典
        """
        if enzyme_name not in self.pathway_enzymes:
            raise ValueError(f"未知的酶名称: {enzyme_name}")
        
        enzyme = self.pathway_enzymes[enzyme_name]
        original_sequence = base_sequence if base_sequence else enzyme.gene_sequence
        
        # 取启动子区域（前200bp）
        promoter_region = original_sequence[:200]
        remaining = original_sequence[200:]
        
        # 设计优化的启动子
        optimized_promoter = list(promoter_region)
        
        modifications = []
        
        # 1. 确保存在强TATA盒 (位置25-30)
        tata_pos = 25
        tata_seq = 'TATAAA'
        if 'TATAAA' not in promoter_region[20:40]:
            for i, nt in enumerate(tata_seq):
                if tata_pos + i < len(optimized_promoter):
                    optimized_promoter[tata_pos + i] = nt
            modifications.append({
                'position': tata_pos,
                'type': 'TATA_box_insertion',
                'original': promoter_region[tata_pos:tata_pos + 6],
                'modified': tata_seq,
                'description': '插入经典TATA盒增强转录起始'
            })
        
        # 2. 确保存在CAAT盒 (位置60-70)
        caat_pos = 65
        caat_seq = 'CCAAT'
        if 'CCAAT' not in promoter_region[50:80]:
            for i, nt in enumerate(caat_seq):
                if caat_pos + i < len(optimized_promoter):
                    optimized_promoter[caat_pos + i] = nt
            modifications.append({
                'position': caat_pos,
                'type': 'CAAT_box_insertion',
                'original': promoter_region[caat_pos:caat_pos + 5],
                'modified': caat_seq,
                'description': '插入CAAT盒增强转录效率'
            })
        
        # 3. 添加增强子元件
        if include_enhancers:
            enhancer_positions = [100, 150]
            enhancer_seq = 'CACGTG'  # E-box元件
            
            for pos in enhancer_positions:
                if pos + len(enhancer_seq) < len(optimized_promoter):
                    for i, nt in enumerate(enhancer_seq):
                        optimized_promoter[pos + i] = nt
                    modifications.append({
                        'position': pos,
                        'type': 'enhancer_insertion',
                        'element': 'E-box (CACGTG)',
                        'description': '插入E-box增强子元件'
                    })
        
        # 组合优化后的序列
        optimized_sequence = ''.join(optimized_promoter) + remaining
        
        # 预测优化前后的表达量
        predicted_original = None
        predicted_optimized = None
        
        if self.predictor:
            pred_original = self.predictor.predict_single(original_sequence)
            predicted_original = pred_original['predicted_transcription_efficiency']
            
            pred_optimized = self.predictor.predict_single(optimized_sequence)
            predicted_optimized = pred_optimized['predicted_transcription_efficiency']
        
        return {
            'target_enzyme': enzyme_name,
            'original_sequence': original_sequence,
            'optimized_sequence': optimized_sequence,
            'promoter_modifications': modifications,
            'predicted_original_expression': predicted_original,
            'predicted_optimized_expression': predicted_optimized,
            'predicted_improvement': predicted_optimized - predicted_original if (predicted_original and predicted_optimized) else None,
            'modification_count': len(modifications)
        }
    
    def generate_optimization_report(self,
                                      output_path: Optional[str] = None) -> Dict[str, Any]:
        """
        生成完整的优化报告
        
        Args:
            output_path: 输出路径（可选）
        
        Returns:
            优化报告字典
        """
        print("=" * 60)
        print("生成人参皂苷合成路径优化报告")
        print("=" * 60)
        
        # 1. 分析路径酶
        enzymes_df = self.analyze_pathway_enzymes()
        
        # 2. 识别瓶颈
        bottlenecks = self.identify_bottlenecks()
        
        # 3. 生成优化建议
        suggestions = self.generate_optimization_suggestions(bottlenecks)
        
        # 4. 为关键瓶颈设计优化的启动子
        promoter_designs = []
        key_bottlenecks = [b for b in bottlenecks if b['is_confirmed_bottleneck'][:2]]
        
        for bottleneck in key_bottlenecks:
            print(f"\n设计 {bottleneck['enzyme_name']} 的优化启动子...")
            design = self.design_optimized_promoter(bottleneck['enzyme_name'])
            promoter_designs.append(design)
            if design['predicted_improvement']:
                print(f"  预测表达量提升: {design['predicted_improvement']:.4f}")
        
        # 5. 构建报告
        report = {
            'analysis_summary': {
                'total_enzymes_analyzed': len(self.pathway_enzymes),
                'bottlenecks_identified': len([b for b in bottlenecks if b['is_confirmed_bottleneck']]),
                'optimization_suggestions': len(suggestions)
            },
            'enzyme_analysis': enzymes_df.to_dict(orient='records'),
            'bottlenecks': bottlenecks,
            'optimization_suggestions': [
                {
                    'target_enzyme': s.target_enzyme,
                    'suggestion_type': s.suggestion_type,
                    'description': s.description,
                    'expected_improvement': s.expected_improvement,
                    'priority': s.priority,
                    'implementation_notes': s.implementation_notes
                }
                for s in suggestions
            ],
            'promoter_designs': promoter_designs,
            'pathway_diagram': {
                'mva_pathway': ['HMGR', 'FPS'],
                'triterpene_synthesis': ['SS', 'SE', 'DS'],
                'modification': ['CYP716A47', 'CYP716A53v2', 'UGT71A27', 'UGT74AE2']
            },
            'recommendations': [
                '1. 优先优化已确认的瓶颈酶（HMGR、SS、CYP450家族）',
                '2. 考虑对关键酶进行启动子工程改造以提高转录效率',
                '3. 评估多基因拷贝策略以增加关键酶的表达量',
                '4. 建议组合使用多种优化策略以获得最佳效果',
                '5. 优化后建议进行实验验证以确认效果'
            ]
        }
        
        # 保存报告
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False, default=str)
            
            print(f"\n优化报告已保存到: {output_path}")
        
        return report
    
    def plot_pathway_analysis(self,
                               enzymes_df: pd.DataFrame,
                               save_path: Optional[str] = None) -> plt.Figure:
        """
        绘制路径分析图
        
        Args:
            enzymes_df: 酶分析结果DataFrame
            save_path: 保存路径
        
        Returns:
            matplotlib Figure对象
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # 1. 各酶预测表达量条形图
        ax = axes[0, 0]
        enzymes_df_sorted = enzymes_df.sort_values('predicted_expression', ascending=True)
        colors = plt.cm.RdYlGn(enzymes_df_sorted['predicted_expression'])
        
        y_pos = np.arange(len(enzymes_df_sorted))
        bars = ax.barh(y_pos, enzymes_df_sorted['predicted_expression'], color=colors)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(enzymes_df_sorted['enzyme_name'], fontsize=10)
        ax.set_xlabel('Predicted Transcription Efficiency', fontsize=11)
        ax.set_title('Predicted Expression Level of Pathway Enzymes', fontsize=13)
        ax.axvline(x=0.3, color='red', linestyle='--', alpha=0.7, label='Threshold (0.3)')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='x')
        
        # 添加数值标签
        for bar in bars:
            width = bar.get_width()
            ax.text(width + 0.01, bar.get_y() + bar.get_height()/2,
                   f'{width:.4f}', va='center', fontsize=9)
        
        # 2. 酶类型分布
        ax = axes[0, 1]
        type_counts = enzymes_df['enzyme_type'].value_counts()
        colors = plt.cm.Set3(np.linspace(0, 1, len(type_counts)))
        
        wedges, texts, autotexts = ax.pie(
            type_counts.values,
            labels=type_counts.index,
            autopct='%1.1f%%',
            colors=colors,
            startangle=90
        )
        ax.set_title('Distribution of Enzyme Types', fontsize=13)
        ax.axis('equal')
        
        # 3. 表达量和重要性散点图
        ax = axes[1, 0]
        if 'importance_score' in enzymes_df.columns and enzymes_df['importance_score'].notna().any():
            sc = ax.scatter(
                enzymes_df['predicted_expression'],
                enzymes_df['importance_score'],
                c=enzymes_df['predicted_expression'],
                cmap='RdYlGn',
                s=150,
                alpha=0.8
            )
            
            # 添加标签
            for _, row in enzymes_df.iterrows():
                ax.annotate(
                    row['enzyme_name'],
                    (row['predicted_expression'], row['importance_score']),
                    fontsize=9,
                    xytext=(5, 5),
                    textcoords='offset points'
                )
            
            ax.set_xlabel('Predicted Expression', fontsize=11)
            ax.set_ylabel('Importance Score', fontsize=11)
            ax.set_title('Expression vs Importance', fontsize=13)
            ax.grid(True, alpha=0.3)
            plt.colorbar(sc, ax=ax, label='Expression Level')
        else:
            ax.text(0.5, 0.5, 'Importance data not available',
                   ha='center', va='center', fontsize=12)
            ax.set_title('Expression vs Importance', fontsize=13)
        
        # 4. 优化建议优先级
        ax = axes[1, 1]
        priority_labels = {1: 'High', 2: 'Medium', 3: 'Low'}
        # 这里简化展示，实际应该从suggestions获取数据
        ax.text(0.5, 0.5, 'Optimization Suggestions Summary:\n\n'
                '• Prioritize bottleneck enzymes with low expression\n'
                '• Focus on promoter engineering first\n'
                '• Consider gene dosage for critical enzymes\n'
                '• Combine multiple strategies for best results',
                ha='center', va='center', fontsize=11,
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        ax.set_title('Optimization Strategy Summary', fontsize=13)
        ax.axis('off')
        
        plt.suptitle('Ginsenoside Biosynthesis Pathway Analysis Report', fontsize=15, y=1.02)
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"路径分析图已保存到: {save_path}")
        
        return fig


def optimize_ginsenoside_pathway(model_path: str,
                                  output_dir: str = './outputs/optimization') -> Dict:
    """
    便捷函数：优化人参皂苷合成路径
    
    Args:
        model_path: 预训练模型路径
        output_dir: 输出目录
    
    Returns:
        优化报告
    """
    optimizer = GinsenosidePathwayOptimizer(model_path=model_path)
    
    # 生成完整优化报告
    report = optimizer.generate_optimization_report(
        output_path=Path(output_dir) / 'optimization_report.json'
    )
    
    # 分析酶并绘制图表
    enzymes_df = optimizer.analyze_pathway_enzymes()
    optimizer.plot_pathway_analysis(
        enzymes_df,
        save_path=Path(output_dir) / 'pathway_analysis.png'
    )
    
    return report
