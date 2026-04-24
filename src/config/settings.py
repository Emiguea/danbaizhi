"""
配置设置模块
包含项目的所有配置参数
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import json


class ModelConfig:
    """
    模型配置
    """
    
    def __init__(self):
        # 序列参数
        self.sequence_length: int = 1000
        self.vocab_size: int = 4  # A, T, C, G
        self.encoding_type: str = 'onehot'  # 'onehot', 'integer', 'kmer'
        
        # 嵌入层参数
        self.embedding_dim: int = 64
        self.use_position_embedding: bool = True
        self.max_position: int = 2000
        
        # LSTM层参数
        self.lstm_units: List[int] = [128, 64]
        self.lstm_dropout: float = 0.2
        self.lstm_recurrent_dropout: float = 0.1
        
        # 注意力层参数
        self.attention_type: str = 'attention_pooling'  # 'bahdanau', 'luong', 'self_attention', 'attention_pooling', 'position_aware'
        self.attention_units: int = 64
        
        # 全连接层参数
        self.dense_units: List[int] = [128, 64]
        self.dense_dropout: float = 0.3
        self.output_activation: str = 'sigmoid'
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        """
        return {
            'sequence_length': self.sequence_length,
            'vocab_size': self.vocab_size,
            'encoding_type': self.encoding_type,
            'embedding_dim': self.embedding_dim,
            'use_position_embedding': self.use_position_embedding,
            'max_position': self.max_position,
            'lstm_units': self.lstm_units,
            'lstm_dropout': self.lstm_dropout,
            'lstm_recurrent_dropout': self.lstm_recurrent_dropout,
            'attention_type': self.attention_type,
            'attention_units': self.attention_units,
            'dense_units': self.dense_units,
            'dense_dropout': self.dense_dropout,
            'output_activation': self.output_activation
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ModelConfig':
        """
        从字典创建配置
        """
        config = cls()
        for key, value in config_dict.items():
            if hasattr(config, key):
                setattr(config, key, value)
        return config


class TrainingConfig:
    """
    训练配置
    """
    
    def __init__(self):
        # 优化器参数
        self.learning_rate: float = 1e-3
        self.optimizer: str = 'adam'
        
        # 训练参数
        self.batch_size: int = 32
        self.epochs: int = 100
        self.patience: int = 15  # 早停耐心值
        
        # 数据划分
        self.test_size: float = 0.2
        self.val_size: float = 0.1
        self.random_state: int = 42
        self.shuffle: bool = True
        
        # 数据增强
        self.use_data_augmentation: bool = False
        self.augmentation_factor: int = 2
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        """
        return {
            'learning_rate': self.learning_rate,
            'optimizer': self.optimizer,
            'batch_size': self.batch_size,
            'epochs': self.epochs,
            'patience': self.patience,
            'test_size': self.test_size,
            'val_size': self.val_size,
            'random_state': self.random_state,
            'shuffle': self.shuffle,
            'use_data_augmentation': self.use_data_augmentation,
            'augmentation_factor': self.augmentation_factor
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'TrainingConfig':
        """
        从字典创建配置
        """
        config = cls()
        for key, value in config_dict.items():
            if hasattr(config, key):
                setattr(config, key, value)
        return config


class DataConfig:
    """
    数据配置
    """
    
    def __init__(self):
        # 数据目录
        self.project_root: Path = Path(__file__).parent.parent.parent
        self.data_dir: Path = self.project_root / 'data'
        self.raw_data_dir: Path = self.data_dir / 'raw'
        self.processed_data_dir: Path = self.data_dir / 'processed'
        
        # 输出目录
        self.output_dir: Path = self.project_root / 'outputs'
        self.model_save_dir: Path = self.output_dir / 'models'
        self.results_dir: Path = self.output_dir / 'results'
        self.figures_dir: Path = self.output_dir / 'figures'
        self.analysis_dir: Path = self.output_dir / 'analysis'
        self.optimization_dir: Path = self.output_dir / 'optimization'
        
        # 合成数据参数
        self.synthetic_samples: int = 1000
        self.synthetic_sequence_length: int = 1000
        self.include_motifs: bool = True
        
        # 文件格式
        self.sequence_file_format: str = 'fasta'  # 'fasta', 'csv', 'tsv'
        self.expression_file_format: str = 'csv'
    
    def ensure_directories(self) -> None:
        """
        确保所有目录存在
        """
        directories = [
            self.raw_data_dir,
            self.processed_data_dir,
            self.model_save_dir,
            self.results_dir,
            self.figures_dir,
            self.analysis_dir,
            self.optimization_dir
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        """
        return {
            'data_dir': str(self.data_dir),
            'raw_data_dir': str(self.raw_data_dir),
            'processed_data_dir': str(self.processed_data_dir),
            'output_dir': str(self.output_dir),
            'model_save_dir': str(self.model_save_dir),
            'results_dir': str(self.results_dir),
            'figures_dir': str(self.figures_dir),
            'analysis_dir': str(self.analysis_dir),
            'optimization_dir': str(self.optimization_dir),
            'synthetic_samples': self.synthetic_samples,
            'synthetic_sequence_length': self.synthetic_sequence_length,
            'include_motifs': self.include_motifs,
            'sequence_file_format': self.sequence_file_format,
            'expression_file_format': self.expression_file_format
        }


class AnalysisConfig:
    """
    分析配置
    """
    
    def __init__(self):
        # 特征重要性分析
        self.attention_window_size: int = 50
        self.attention_step: int = 10
        self.top_regions_count: int = 10
        self.top_positions_count: int = 20
        
        # 基序分析
        self.known_motifs: Dict[str, str] = {
            'TATA_box': 'TATAAA',
            'CAAT_box': 'CCAAT',
            'GC_box': 'GGGCGG',
            'TATA_like': 'TATAAT'
        }
        
        # 可视化
        self.plot_dpi: int = 300
        self.figsize: tuple = (16, 12)
        self.show_top_n: int = 10
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        """
        return {
            'attention_window_size': self.attention_window_size,
            'attention_step': self.attention_step,
            'top_regions_count': self.top_regions_count,
            'top_positions_count': self.top_positions_count,
            'known_motifs': self.known_motifs,
            'plot_dpi': self.plot_dpi,
            'figsize': self.figsize,
            'show_top_n': self.show_top_n
        }


class OptimizationConfig:
    """
    优化配置
    """
    
    def __init__(self):
        # 瓶颈识别阈值
        self.expression_threshold: float = 0.3
        self.importance_threshold: float = 0.5
        
        # 关键酶列表（基于生物学知识）
        self.key_enzymes: List[str] = [
            'HMGR',  # MVA路径关键限速酶
            'SS',    # 角鲨烯合酶
            'SE',    # 角鲨烯环氧酶
            'DS',    # 达玛烯二醇合酶
            'CYP716A47'  # 原人参二醇合成酶
        ]
        
        # 强启动子元件
        self.strong_promoter_elements: Dict[str, List[str]] = {
            'TATA_box_variant': ['TATAAA', 'TATAAT', 'TATATA'],
            'CAAT_box': ['CCAAT', 'CAAT'],
            'GC_box': ['GGGCGG', 'CCGCCC'],
            'enhancer_elements': ['GATAAG', 'CACGTG', 'TGACGT']
        }
        
        # 优化建议优先级
        self.priority_labels: Dict[int, str] = {
            1: '高优先级',
            2: '中优先级',
            3: '低优先级'
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        """
        return {
            'expression_threshold': self.expression_threshold,
            'importance_threshold': self.importance_threshold,
            'key_enzymes': self.key_enzymes,
            'strong_promoter_elements': self.strong_promoter_elements,
            'priority_labels': self.priority_labels
        }


class Config:
    """
    主配置类
    """
    
    def __init__(self):
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.data = DataConfig()
        self.analysis = AnalysisConfig()
        self.optimization = OptimizationConfig()
        
        # 确保目录存在
        self.data.ensure_directories()
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        """
        return {
            'model': self.model.to_dict(),
            'training': self.training.to_dict(),
            'data': self.data.to_dict(),
            'analysis': self.analysis.to_dict(),
            'optimization': self.optimization.to_dict()
        }
    
    def save(self, filepath: str) -> None:
        """
        保存配置到文件
        
        Args:
            filepath: 文件路径
        """
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"配置已保存到: {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'Config':
        """
        从文件加载配置
        
        Args:
            filepath: 文件路径
        
        Returns:
            Config实例
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        
        config = cls()
        
        if 'model' in config_dict:
            config.model = ModelConfig.from_dict(config_dict['model'])
        if 'training' in config_dict:
            config.training = TrainingConfig.from_dict(config_dict['training'])
        
        return config
    
    def __str__(self) -> str:
        """
        字符串表示
        """
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)


# 全局配置实例
config = Config()
