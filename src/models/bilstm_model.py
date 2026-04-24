"""
BiLSTM DNA-RNA转录预测模型
基于双向LSTM网络，集成注意力机制，用于预测DNA序列的转录效率
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, callbacks, losses, metrics
from tensorflow.keras import backend as K
from typing import Optional, Tuple, List, Dict, Any
import numpy as np
import os
from pathlib import Path

from .attention import (
    BahdanauAttention,
    LuongAttention,
    SelfAttention,
    AttentionPooling,
    PositionAwareAttention
)


class BiLSTMWithAttention(Model):
    """
    带注意力机制的双向LSTM模型
    
    用于DNA序列到RNA表达量的回归预测
    """
    
    def __init__(self,
                 sequence_length: int = 1000,
                 embedding_dim: int = 64,
                 vocab_size: int = 4,
                 lstm_units: List[int] = [128, 64],
                 lstm_dropout: float = 0.2,
                 lstm_recurrent_dropout: float = 0.1,
                 attention_type: str = 'attention_pooling',
                 attention_units: int = 64,
                 dense_units: List[int] = [128, 64],
                 dense_dropout: float = 0.3,
                 output_activation: str = 'sigmoid',
                 use_position_embedding: bool = True,
                 max_position: int = 2000,
                 **kwargs):
        """
        初始化BiLSTM注意力模型
        
        Args:
            sequence_length: 输入序列长度
            embedding_dim: 嵌入维度
            vocab_size: 词汇表大小（核苷酸种类数）
            lstm_units: LSTM层单元数列表
            lstm_dropout: LSTM层dropout率
            lstm_recurrent_dropout: LSTM层循环dropout率
            attention_type: 注意力类型，可选:
                - 'bahdanau': Bahdanau注意力
                - 'luong': Luong注意力
                - 'self_attention': 自注意力
                - 'attention_pooling': 注意力池化
                - 'position_aware': 位置感知注意力
            attention_units: 注意力单元数
            dense_units: 全连接层单元数列表
            dense_dropout: 全连接层dropout率
            output_activation: 输出层激活函数
            use_position_embedding: 是否使用位置嵌入
            max_position: 最大位置数
            **kwargs: 其他参数
        """
        super(BiLSTMWithAttention, self).__init__(**kwargs)
        
        self.sequence_length = sequence_length
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size
        self.lstm_units = lstm_units
        self.attention_type = attention_type
        self.attention_units = attention_units
        self.use_position_embedding = use_position_embedding
        
        # 嵌入层
        self.embedding = layers.Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            input_length=sequence_length,
            name='embedding'
        )
        
        # 位置嵌入层（可选）
        if use_position_embedding:
            self.position_embedding = layers.Embedding(
                input_dim=max_position,
                output_dim=embedding_dim,
                name='position_embedding'
            )
        
        # BiLSTM层
        self.bilstm_layers = []
        for i, units in enumerate(lstm_units):
            return_sequences = (i < len(lstm_units) - 1) or (attention_type in ['self_attention', 'attention_pooling', 'position_aware'])
            lstm_layer = layers.Bidirectional(
                layers.LSTM(
                    units=units,
                    return_sequences=return_sequences,
                    dropout=lstm_dropout,
                    recurrent_dropout=lstm_recurrent_dropout,
                    kernel_initializer='glorot_uniform',
                    recurrent_initializer='orthogonal'
                ),
                name=f'bilstm_{i+1}'
            )
            self.bilstm_layers.append(lstm_layer)
        
        # 注意力层
        self.attention_layer = self._build_attention_layer(attention_type, attention_units)
        
        # 全连接层
        self.dense_layers = []
        self.dropout_layers = []
        
        for i, units in enumerate(dense_units):
            dense_layer = layers.Dense(
                units=units,
                activation='relu',
                kernel_initializer='he_normal',
                name=f'dense_{i+1}'
            )
            dropout_layer = layers.Dropout(rate=dense_dropout, name=f'dropout_{i+1}')
            
            self.dense_layers.append(dense_layer)
            self.dropout_layers.append(dropout_layer)
        
        # 输出层
        self.output_layer = layers.Dense(
            units=1,
            activation=output_activation,
            kernel_initializer='glorot_uniform',
            name='output'
        )
        
        # 存储注意力权重
        self.last_attention_weights = None
    
    def _build_attention_layer(self, attention_type: str, units: int):
        """
        构建注意力层
        
        Args:
            attention_type: 注意力类型
            units: 注意力单元数
        
        Returns:
            注意力层
        """
        if attention_type == 'bahdanau':
            return BahdanauAttention(units=units, return_attention_weights=True)
        elif attention_type == 'luong':
            return LuongAttention(units=units, score_function='general', return_attention_weights=True)
        elif attention_type == 'self_attention':
            return SelfAttention(num_heads=4, key_dim=units, return_attention_weights=True)
        elif attention_type == 'attention_pooling':
            return AttentionPooling(hidden_units=units, return_attention_weights=True)
        elif attention_type == 'position_aware':
            return PositionAwareAttention(
                max_position=2000,
                position_embedding_dim=units,
                hidden_units=units,
                return_attention_weights=True
            )
        else:
            raise ValueError(f"不支持的注意力类型: {attention_type}")
    
    def call(self,
             inputs: tf.Tensor,
             training: bool = None,
             return_attention: bool = False) -> tf.Tensor:
        """
        前向传播
        
        Args:
            inputs: 输入张量，形状 (batch_size, sequence_length) 或 (batch_size, sequence_length, 4)
                - 整数编码: (batch_size, sequence_length)
                - One-hot编码: (batch_size, sequence_length, 4)
            training: 是否训练模式
            return_attention: 是否返回注意力权重
        
        Returns:
            预测结果，如果return_attention=True还返回注意力权重
        """
        x = inputs
        
        # 处理不同的输入格式
        if len(x.shape) == 3 and x.shape[-1] == self.vocab_size:
            # One-hot编码输入，不需要嵌入层
            pass
        else:
            # 整数编码输入，需要嵌入层
            x = self.embedding(x)
            
            # 添加位置嵌入
            if self.use_position_embedding:
                batch_size = tf.shape(x)[0]
                sequence_length = tf.shape(x)[1]
                
                # 创建位置索引
                positions = tf.range(sequence_length, dtype=tf.int32)
                positions = tf.expand_dims(positions, 0)
                positions = tf.tile(positions, [batch_size, 1])
                
                # 添加位置嵌入
                pos_emb = self.position_embedding(positions)
                x = x + pos_emb
        
        # BiLSTM层
        for lstm_layer in self.bilstm_layers:
            x = lstm_layer(x, training=training)
        
        # 注意力层
        attention_weights = None
        
        if self.attention_type in ['bahdanau', 'luong']:
            # 对于Bahdanau和Luong注意力，需要query和values
            # 使用最后一个时间步作为query，整个序列作为values
            if len(x.shape) == 3:
                query = x[:, -1, :]  # 取最后一个时间步
                x, attention_weights = self.attention_layer(
                    query=query,
                    values=x,
                    training=training
                )
        else:
            # 对于自注意力、注意力池化和位置感知注意力
            x, attention_weights = self.attention_layer(x, training=training)
        
        # 存储注意力权重
        self.last_attention_weights = attention_weights
        
        # 全连接层
        for dense_layer, dropout_layer in zip(self.dense_layers, self.dropout_layers):
            x = dense_layer(x)
            x = dropout_layer(x, training=training)
        
        # 输出层
        output = self.output_layer(x)
        
        if return_attention:
            return output, attention_weights
        return output
    
    def get_attention_weights(self, inputs: tf.Tensor) -> np.ndarray:
        """
        获取输入序列的注意力权重
        
        Args:
            inputs: 输入序列
        
        Returns:
            注意力权重数组
        """
        _, attention_weights = self(inputs, training=False, return_attention=True)
        return attention_weights.numpy()
    
    def build_graph(self, input_shape: Tuple[int, ...]) -> Model:
        """
        构建模型图，用于summary
        
        Args:
            input_shape: 输入形状，例如 (sequence_length,) 或 (sequence_length, 4)
        
        Returns:
            Keras Model对象
        """
        inputs = layers.Input(shape=input_shape)
        outputs = self.call(inputs, training=False)
        return Model(inputs=inputs, outputs=outputs)


class TranscriptionPredictor:
    """
    DNA-RNA转录预测器
    
    封装BiLSTM模型，提供训练、预测、评估等功能
    """
    
    def __init__(self,
                 sequence_length: int = 1000,
                 embedding_dim: int = 64,
                 vocab_size: int = 4,
                 lstm_units: List[int] = [128, 64],
                 attention_type: str = 'attention_pooling',
                 attention_units: int = 64,
                 dense_units: List[int] = [128, 64],
                 learning_rate: float = 1e-3,
                 use_position_embedding: bool = True,
                 model_save_dir: str = './outputs/models'):
        """
        初始化转录预测器
        
        Args:
            sequence_length: 序列长度
            embedding_dim: 嵌入维度
            vocab_size: 词汇表大小
            lstm_units: LSTM层单元数
            attention_type: 注意力类型
            attention_units: 注意力单元数
            dense_units: 全连接层单元数
            learning_rate: 学习率
            use_position_embedding: 是否使用位置嵌入
            model_save_dir: 模型保存目录
        """
        self.sequence_length = sequence_length
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size
        self.lstm_units = lstm_units
        self.attention_type = attention_type
        self.attention_units = attention_units
        self.dense_units = dense_units
        self.learning_rate = learning_rate
        self.use_position_embedding = use_position_embedding
        self.model_save_dir = Path(model_save_dir)
        self.model_save_dir.mkdir(parents=True, exist_ok=True)
        
        # 构建模型
        self.model = self._build_model()
        
        # 编译模型
        self._compile_model()
        
        # 历史记录
        self.history = None
    
    def _build_model(self) -> BiLSTMWithAttention:
        """
        构建模型
        
        Returns:
            BiLSTM模型
        """
        model = BiLSTMWithAttention(
            sequence_length=self.sequence_length,
            embedding_dim=self.embedding_dim,
            vocab_size=self.vocab_size,
            lstm_units=self.lstm_units,
            attention_type=self.attention_type,
            attention_units=self.attention_units,
            dense_units=self.dense_units,
            use_position_embedding=self.use_position_embedding
        )
        return model
    
    def _compile_model(self) -> None:
        """
        编译模型
        """
        optimizer = optimizers.Adam(learning_rate=self.learning_rate)
        
        # 使用回归损失函数
        loss = losses.MeanSquaredError()
        
        # 使用回归指标
        metrics_list = [
            metrics.MeanAbsoluteError(name='mae'),
            metrics.RootMeanSquaredError(name='rmse'),
            metrics.MeanAbsolutePercentageError(name='mape')
        ]
        
        self.model.compile(optimizer=optimizer, loss=loss, metrics=metrics_list)
    
    def train(self,
              X_train: np.ndarray,
              y_train: np.ndarray,
              X_val: np.ndarray,
              y_val: np.ndarray,
              batch_size: int = 32,
              epochs: int = 100,
              patience: int = 15,
              verbose: int = 1,
              callbacks_list: Optional[List] = None) -> Dict:
        """
        训练模型
        
        Args:
            X_train: 训练集特征
            y_train: 训练集标签
            X_val: 验证集特征
            y_val: 验证集标签
            batch_size: 批次大小
            epochs: 最大训练轮数
            patience: 早停耐心值
            verbose: 日志详细程度
            callbacks_list: 自定义回调列表
        
        Returns:
            训练历史
        """
        # 准备默认回调
        default_callbacks = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=verbose
            ),
            callbacks.ModelCheckpoint(
                filepath=str(self.model_save_dir / 'best_model.h5'),
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=True,
                verbose=verbose
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=patience // 2,
                min_lr=1e-6,
                verbose=verbose
            )
        ]
        
        # 合并回调
        if callbacks_list is None:
            callbacks_list = default_callbacks
        else:
            callbacks_list = default_callbacks + callbacks_list
        
        # 训练模型
        self.history = self.model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks_list,
            verbose=verbose
        )
        
        # 保存最终模型
        self.save_model(self.model_save_dir / 'final_model')
        
        return self.history.history
    
    def predict(self, X: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """
        预测转录效率
        
        Args:
            X: 输入特征
            batch_size: 批次大小
        
        Returns:
            预测的转录效率
        """
        return self.model.predict(X, batch_size=batch_size, verbose=0).flatten()
    
    def predict_with_attention(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        预测并返回注意力权重
        
        Args:
            X: 输入特征
        
        Returns:
            (预测结果, 注意力权重)
        """
        predictions, attention_weights = self.model.call(
            tf.convert_to_tensor(X),
            training=False,
            return_attention=True
        )
        return predictions.numpy().flatten(), attention_weights.numpy()
    
    def evaluate(self, X: np.ndarray, y: np.ndarray, batch_size: int = 32) -> Dict:
        """
        评估模型性能
        
        Args:
            X: 输入特征
            y: 真实标签
            batch_size: 批次大小
        
        Returns:
            评估指标字典
        """
        results = self.model.evaluate(X, y, batch_size=batch_size, verbose=0, return_dict=True)
        
        # 计算R²分数
        predictions = self.predict(X)
        ss_res = np.sum((y - predictions) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        results['r2'] = r2
        
        return results
    
    def save_model(self, filepath: str) -> None:
        """
        保存模型
        
        Args:
            filepath: 文件路径
        """
        filepath = Path(filepath)
        
        # 保存权重
        self.model.save_weights(str(filepath) + '.weights.h5')
        
        # 保存模型配置
        config = {
            'sequence_length': self.sequence_length,
            'embedding_dim': self.embedding_dim,
            'vocab_size': self.vocab_size,
            'lstm_units': self.lstm_units,
            'attention_type': self.attention_type,
            'attention_units': self.attention_units,
            'dense_units': self.dense_units,
            'learning_rate': self.learning_rate,
            'use_position_embedding': self.use_position_embedding
        }
        
        import json
        with open(str(filepath) + '_config.json', 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"模型已保存到: {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str) -> 'TranscriptionPredictor':
        """
        加载模型
        
        Args:
            filepath: 文件路径
        
        Returns:
            加载后的预测器
        """
        import json
        
        filepath = Path(filepath)
        
        # 加载配置
        with open(str(filepath) + '_config.json', 'r') as f:
            config = json.load(f)
        
        # 创建预测器
        predictor = cls(**config)
        
        # 加载权重
        predictor.model.load_weights(str(filepath) + '.weights.h5')
        
        print(f"模型已从 {filepath} 加载")
        
        return predictor
    
    def get_model_summary(self, input_shape: Optional[Tuple] = None) -> None:
        """
        打印模型摘要
        
        Args:
            input_shape: 输入形状，例如 (1000,) 或 (1000, 4)
        """
        if input_shape is None:
            input_shape = (self.sequence_length,)
        
        # 构建模型图
        graph_model = self.model.build_graph(input_shape)
        graph_model.summary()
