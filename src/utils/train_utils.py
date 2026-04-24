"""
训练工具模块
提供模型训练、评估、可视化等功能
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import json
import matplotlib.pyplot as plt
import seaborn as sns

from ..data.dataset import YeastDataset
from ..models.bilstm_model import TranscriptionPredictor


class TrainingConfig:
    """
    训练配置类
    """
    
    def __init__(self,
                 sequence_length: int = 1000,
                 embedding_dim: int = 64,
                 lstm_units: List[int] = [128, 64],
                 attention_type: str = 'attention_pooling',
                 attention_units: int = 64,
                 dense_units: List[int] = [128, 64],
                 learning_rate: float = 1e-3,
                 batch_size: int = 32,
                 epochs: int = 100,
                 patience: int = 15,
                 test_size: float = 0.2,
                 val_size: float = 0.1,
                 random_state: int = 42,
                 encoding_type: str = 'onehot',
                 use_position_embedding: bool = True):
        """
        初始化训练配置
        
        Args:
            sequence_length: 序列长度
            embedding_dim: 嵌入维度
            lstm_units: LSTM层单元数
            attention_type: 注意力类型
            attention_units: 注意力单元数
            dense_units: 全连接层单元数
            learning_rate: 学习率
            batch_size: 批次大小
            epochs: 最大训练轮数
            patience: 早停耐心值
            test_size: 测试集比例
            val_size: 验证集比例
            random_state: 随机种子
            encoding_type: 编码类型
            use_position_embedding: 是否使用位置嵌入
        """
        self.sequence_length = sequence_length
        self.embedding_dim = embedding_dim
        self.lstm_units = lstm_units
        self.attention_type = attention_type
        self.attention_units = attention_units
        self.dense_units = dense_units
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
        self.encoding_type = encoding_type
        self.use_position_embedding = use_position_embedding
    
    def to_dict(self) -> Dict:
        """
        转换为字典
        
        Returns:
            配置字典
        """
        return {
            'sequence_length': self.sequence_length,
            'embedding_dim': self.embedding_dim,
            'lstm_units': self.lstm_units,
            'attention_type': self.attention_type,
            'attention_units': self.attention_units,
            'dense_units': self.dense_units,
            'learning_rate': self.learning_rate,
            'batch_size': self.batch_size,
            'epochs': self.epochs,
            'patience': self.patience,
            'test_size': self.test_size,
            'val_size': self.val_size,
            'random_state': self.random_state,
            'encoding_type': self.encoding_type,
            'use_position_embedding': self.use_position_embedding
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict) -> 'TrainingConfig':
        """
        从字典创建配置
        
        Args:
            config_dict: 配置字典
        
        Returns:
            TrainingConfig实例
        """
        return cls(**config_dict)


class Trainer:
    """
    训练器类
    负责模型的训练、评估和保存
    """
    
    def __init__(self,
                 config: Optional[TrainingConfig] = None,
                 output_dir: str = './outputs'):
        """
        初始化训练器
        
        Args:
            config: 训练配置
            output_dir: 输出目录
        """
        self.config = config if config is not None else TrainingConfig()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建子目录
        self.model_dir = self.output_dir / 'models'
        self.results_dir = self.output_dir / 'results'
        self.figures_dir = self.output_dir / 'figures'
        
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        
        # 数据和模型
        self.dataset: Optional[YeastDataset] = None
        self.predictor: Optional[TranscriptionPredictor] = None
        self.X_train: Optional[np.ndarray] = None
        self.X_val: Optional[np.ndarray] = None
        self.X_test: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None
        self.y_val: Optional[np.ndarray] = None
        self.y_test: Optional[np.ndarray] = None
        self.training_history: Optional[Dict] = None
        self.evaluation_results: Optional[Dict] = None
    
    def load_or_generate_data(self,
                               sequence_file: Optional[str] = None,
                               expression_file: Optional[str] = None,
                               file_format: str = 'fasta',
                               num_samples: int = 1000,
                               sequence_length: Optional[int] = None) -> None:
        """
        加载或生成数据
        
        Args:
            sequence_file: 序列文件路径（可选，不提供则生成合成数据）
            expression_file: 表达量文件路径（可选）
            file_format: 文件格式
            num_samples: 合成数据样本数
            sequence_length: 合成数据序列长度
        """
        self.dataset = YeastDataset()
        
        if sequence_file and expression_file:
            # 从文件加载
            print(f"从文件加载数据...")
            self.dataset.load_from_files(sequence_file, expression_file, file_format)
        else:
            # 生成合成数据
            print(f"生成合成酵母菌基因组数据...")
            seq_length = sequence_length if sequence_length else self.config.sequence_length
            self.dataset.generate_synthetic_data(
                num_samples=num_samples,
                sequence_length=seq_length,
                include_motifs=True
            )
    
    def prepare_data(self) -> None:
        """
        准备训练数据
        """
        if self.dataset is None:
            raise ValueError("数据集未加载，请先调用 load_or_generate_data()")
        
        print("准备训练数据...")
        
        # 划分数据集
        (self.X_train, self.X_val, self.X_test,
         self.y_train, self.y_val, self.y_test) = self.dataset.split_dataset(
            test_size=self.config.test_size,
            val_size=self.config.val_size,
            random_state=self.config.random_state,
            shuffle=True
        )
        
        print(f"数据准备完成:")
        print(f"  X_train shape: {self.X_train.shape}")
        print(f"  X_val shape: {self.X_val.shape}")
        print(f"  X_test shape: {self.X_test.shape}")
    
    def build_model(self) -> None:
        """
        构建模型
        """
        print("构建模型...")
        
        # 确定vocab_size
        if self.config.encoding_type == 'onehot':
            vocab_size = 4
        elif self.config.encoding_type == 'integer':
            vocab_size = 5  # 包括N
        else:
            vocab_size = 4
        
        self.predictor = TranscriptionPredictor(
            sequence_length=self.config.sequence_length,
            embedding_dim=self.config.embedding_dim,
            vocab_size=vocab_size,
            lstm_units=self.config.lstm_units,
            attention_type=self.config.attention_type,
            attention_units=self.config.attention_units,
            dense_units=self.config.dense_units,
            learning_rate=self.config.learning_rate,
            use_position_embedding=self.config.use_position_embedding,
            model_save_dir=str(self.model_dir)
        )
        
        # 打印模型摘要
        input_shape = self.X_train.shape[1:] if len(self.X_train.shape) > 2 else (self.config.sequence_length,)
        self.predictor.get_model_summary(input_shape=input_shape)
    
    def train_model(self, verbose: int = 1) -> Dict:
        """
        训练模型
        
        Args:
            verbose: 日志详细程度
        
        Returns:
            训练历史
        """
        if self.predictor is None:
            raise ValueError("模型未构建，请先调用 build_model()")
        
        if self.X_train is None:
            raise ValueError("数据未准备，请先调用 prepare_data()")
        
        print("开始训练模型...")
        
        self.training_history = self.predictor.train(
            X_train=self.X_train,
            y_train=self.y_train,
            X_val=self.X_val,
            y_val=self.y_val,
            batch_size=self.config.batch_size,
            epochs=self.config.epochs,
            patience=self.config.patience,
            verbose=verbose
        )
        
        print("模型训练完成!")
        
        return self.training_history
    
    def evaluate_model(self) -> Dict:
        """
        评估模型性能
        
        Returns:
            评估结果
        """
        if self.predictor is None:
            raise ValueError("模型未构建")
        
        if self.X_test is None:
            raise ValueError("测试数据未准备")
        
        print("评估模型性能...")
        
        self.evaluation_results = self.predictor.evaluate(
            self.X_test, self.y_test
        )
        
        print("\n测试集评估结果:")
        for metric, value in self.evaluation_results.items():
            print(f"  {metric}: {value:.4f}")
        
        return self.evaluation_results
    
    def generate_predictions(self) -> np.ndarray:
        """
        生成预测结果
        
        Returns:
            预测结果
        """
        if self.predictor is None:
            raise ValueError("模型未构建")
        
        if self.X_test is None:
            raise ValueError("测试数据未准备")
        
        print("生成预测结果...")
        
        predictions = self.predictor.predict(self.X_test)
        
        # 保存预测结果
        results_df = pd.DataFrame({
            'true_value': self.y_test,
            'predicted_value': predictions
        })
        
        # 如果有逆转换，恢复原始值
        if self.dataset and self.dataset.scaler:
            results_df['true_value_original'] = self.dataset.inverse_transform_expression(
                self.y_test
            )
            results_df['predicted_value_original'] = self.dataset.inverse_transform_expression(
                predictions
            )
        
        results_df.to_csv(self.results_dir / 'predictions.csv', index=False)
        
        return predictions
    
    def plot_training_history(self, save: bool = True) -> plt.Figure:
        """
        绘制训练历史
        
        Args:
            save: 是否保存
        
        Returns:
            matplotlib Figure对象
        """
        if self.training_history is None:
            raise ValueError("训练历史为空")
        
        print("绘制训练历史...")
        
        history = self.training_history
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # 损失曲线
        ax = axes[0]
        ax.plot(history['loss'], label='Train Loss', color='blue', linewidth=2)
        ax.plot(history['val_loss'], label='Validation Loss', color='orange', linewidth=2)
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss (MSE)', fontsize=12)
        ax.set_title('Training and Validation Loss', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # MAE曲线
        ax = axes[1]
        if 'mae' in history:
            ax.plot(history['mae'], label='Train MAE', color='blue', linewidth=2)
            ax.plot(history['val_mae'], label='Validation MAE', color='orange', linewidth=2)
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel('MAE', fontsize=12)
            ax.set_title('Training and Validation MAE', fontsize=14)
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            fig.savefig(self.figures_dir / 'training_history.png', dpi=300, bbox_inches='tight')
            print(f"训练历史图已保存到: {self.figures_dir / 'training_history.png'}")
        
        return fig
    
    def plot_predictions(self, save: bool = True) -> plt.Figure:
        """
        绘制预测结果对比图
        
        Args:
            save: 是否保存
        
        Returns:
            matplotlib Figure对象
        """
        predictions_file = self.results_dir / 'predictions.csv'
        if not predictions_file.exists():
            predictions = self.generate_predictions()
            results_df = pd.DataFrame({
                'true_value': self.y_test,
                'predicted_value': predictions
            })
        else:
            results_df = pd.read_csv(predictions_file)
        
        print("绘制预测结果对比图...")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # 散点图：真实值 vs 预测值
        ax = axes[0]
        true_vals = results_df['true_value']
        pred_vals = results_df['predicted_value']
        
        ax.scatter(true_vals, pred_vals, alpha=0.5, s=20, edgecolor='none')
        
        # 添加对角线
        min_val = min(true_vals.min(), pred_vals.min())
        max_val = max(true_vals.max(), pred_vals.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        
        # 计算R²
        ss_res = np.sum((true_vals - pred_vals) ** 2)
        ss_tot = np.sum((true_vals - np.mean(true_vals)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        ax.set_xlabel('True Expression Level', fontsize=12)
        ax.set_ylabel('Predicted Expression Level', fontsize=12)
        ax.set_title(f'Prediction vs True Values (R² = {r2:.4f})', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # 残差图
        ax = axes[1]
        residuals = true_vals - pred_vals
        ax.scatter(pred_vals, residuals, alpha=0.5, s=20, edgecolor='none')
        ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
        ax.set_xlabel('Predicted Values', fontsize=12)
        ax.set_ylabel('Residuals', fontsize=12)
        ax.set_title('Residual Plot', fontsize=14)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            fig.savefig(self.figures_dir / 'prediction_results.png', dpi=300, bbox_inches='tight')
            print(f"预测结果图已保存到: {self.figures_dir / 'prediction_results.png'}")
        
        return fig
    
    def save_config(self) -> None:
        """
        保存配置
        """
        config_path = self.output_dir / 'training_config.json'
        
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(self.config.to_dict(), f, indent=2, ensure_ascii=False)
        
        print(f"配置已保存到: {config_path}")
    
    def save_evaluation_results(self) -> None:
        """
        保存评估结果
        """
        if self.evaluation_results is None:
            return
        
        results_path = self.results_dir / 'evaluation_results.json'
        
        # 转换numpy类型为Python原生类型
        results_serializable = {
            k: float(v) if isinstance(v, (np.float32, np.float64, np.ndarray)) else v
            for k, v in self.evaluation_results.items()
        }
        
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results_serializable, f, indent=2, ensure_ascii=False)
        
        print(f"评估结果已保存到: {results_path}")
    
    def run_full_training(self,
                          sequence_file: Optional[str] = None,
                          expression_file: Optional[str] = None,
                          num_samples: int = 1000,
                          verbose: int = 1) -> Dict:
        """
        运行完整的训练流程
        
        Args:
            sequence_file: 序列文件路径
            expression_file: 表达量文件路径
            num_samples: 合成数据样本数
            verbose: 日志详细程度
        
        Returns:
            包含所有结果的字典
        """
        print("=" * 60)
        print("开始完整训练流程")
        print("=" * 60)
        
        # 1. 加载或生成数据
        self.load_or_generate_data(
            sequence_file=sequence_file,
            expression_file=expression_file,
            num_samples=num_samples,
            sequence_length=self.config.sequence_length
        )
        
        # 2. 准备数据
        self.prepare_data()
        
        # 3. 构建模型
        self.build_model()
        
        # 4. 训练模型
        self.train_model(verbose=verbose)
        
        # 5. 评估模型
        self.evaluate_model()
        
        # 6. 生成预测
        self.generate_predictions()
        
        # 7. 绘制图表
        self.plot_training_history()
        self.plot_predictions()
        
        # 8. 保存配置和结果
        self.save_config()
        self.save_evaluation_results()
        
        print("\n" + "=" * 60)
        print("完整训练流程完成!")
        print(f"结果保存目录: {self.output_dir}")
        print("=" * 60)
        
        return {
            'training_history': self.training_history,
            'evaluation_results': self.evaluation_results,
            'model_path': str(self.model_dir / 'final_model'),
            'output_dir': str(self.output_dir)
        }
