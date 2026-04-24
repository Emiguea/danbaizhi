"""
DNA-RNA转录预测模型
基于BiLSTM网络与注意力机制的基因转录效率预测系统

模块结构:
- models: 模型定义（BiLSTM、注意力机制）
- data: 数据处理（序列编码、数据集加载）
- utils: 工具函数（训练、预测、分析、优化）
- config: 配置设置
"""

__version__ = '1.0.0'
__author__ = 'DNA-RNA Transcription Prediction Team'

# 导出主要模块
from . import models
from . import data
from . import utils
from . import config

# 导出常用类和函数，方便用户使用
from .models.bilstm_model import BiLSTMWithAttention, TranscriptionPredictor
from .models.attention import (
    BahdanauAttention,
    LuongAttention,
    SelfAttention,
    AttentionPooling,
    PositionAwareAttention
)

from .data.dataset import YeastDataset
from .data.encoding import (
    DNAEncoder,
    OneHotEncoder,
    KmerEncoder,
    IntegerEncoder,
    SequenceEncoder
)

from .utils.train_utils import Trainer, TrainingConfig
from .utils.predict_utils import SequencePredictor, quick_predict
from .utils.feature_analysis import FeatureImportanceAnalyzer, analyze_sequence_features
from .utils.ginsenoside_optimization import (
    GinsenosidePathwayOptimizer,
    optimize_ginsenoside_pathway,
    EnzymeType,
    PathwayEnzyme,
    OptimizationSuggestion
)

from .config.settings import config, Config, ModelConfig, TrainingConfig, DataConfig
