"""
注意力机制模块
实现多种注意力机制，用于增强BiLSTM模型的特征提取能力
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, initializers, constraints, regularizers
from typing import Optional, Tuple, List
import numpy as np


class BahdanauAttention(layers.Layer):
    """
    Bahdanau注意力机制（加性注意力）
    
    公式: score(h_t, h_s) = v_a^T * tanh(W_a * [h_t; h_s])
    """
    
    def __init__(self, 
                 units: int,
                 return_attention_weights: bool = False,
                 **kwargs):
        """
        初始化Bahdanau注意力层
        
        Args:
            units: 注意力单元数
            return_attention_weights: 是否返回注意力权重
            **kwargs: 其他参数
        """
        super(BahdanauAttention, self).__init__(**kwargs)
        self.units = units
        self.return_attention_weights = return_attention_weights
        
        # 定义可训练参数
        self.W1 = layers.Dense(units)
        self.W2 = layers.Dense(units)
        self.V = layers.Dense(1)
    
    def build(self, input_shape):
        """
        构建层，初始化参数
        """
        super(BahdanauAttention, self).build(input_shape)
    
    def call(self, 
             query: tf.Tensor,
             values: tf.Tensor,
             mask: Optional[tf.Tensor] = None,
             training: bool = None) -> tf.Tensor:
        """
        前向传播
        
        Args:
            query: 查询向量，形状 (batch_size, query_features)
            values: 值向量（同时作为键），形状 (batch_size, sequence_length, value_features)
            mask: 掩码，形状 (batch_size, sequence_length)
            training: 是否训练模式
        
        Returns:
            上下文向量，形状 (batch_size, value_features)
            如果 return_attention_weights=True，还返回注意力权重
        """
        # 扩展query维度以匹配values
        # query shape: (batch_size, 1, query_features)
        query_with_time_axis = tf.expand_dims(query, 1)
        
        # 计算注意力分数
        # score shape: (batch_size, sequence_length, 1)
        score = self.V(tf.nn.tanh(self.W1(query_with_time_axis) + self.W2(values)))
        
        # 应用掩码（如果提供）
        if mask is not None:
            mask = tf.expand_dims(mask, -1)  # (batch_size, sequence_length, 1)
            score = tf.where(mask, score, -1e9)
        
        # 计算注意力权重
        # attention_weights shape: (batch_size, sequence_length, 1)
        attention_weights = tf.nn.softmax(score, axis=1)
        
        # 计算上下文向量
        # context_vector shape: (batch_size, value_features)
        context_vector = attention_weights * values
        context_vector = tf.reduce_sum(context_vector, axis=1)
        
        if self.return_attention_weights:
            return context_vector, attention_weights
        return context_vector
    
    def compute_output_shape(self, input_shape):
        """
        计算输出形状
        
        Args:
            input_shape: 输入形状，是 (query_shape, values_shape) 的元组
                - query_shape: (batch_size, query_features)
                - values_shape: (batch_size, sequence_length, value_features)
        
        Returns:
            输出形状：
                - 如果 return_attention_weights=False: (batch_size, value_features)
                - 如果 return_attention_weights=True: ((batch_size, value_features), (batch_size, sequence_length, 1))
        """
        if isinstance(input_shape, tuple):
            # input_shape 是 (query_shape, values_shape)
            values_shape = input_shape[1]
            batch_size = values_shape[0]
            value_features = values_shape[2]
            sequence_length = values_shape[1]
        else:
            # 这种情况不应该发生，因为 BahdanauAttention 需要两个输入
            batch_size = input_shape[0]
            value_features = input_shape[2]
            sequence_length = input_shape[1]
        
        context_vector_shape = (batch_size, value_features)
        
        if self.return_attention_weights:
            # 返回 (context_vector, attention_weights)
            attention_weights_shape = (batch_size, sequence_length, 1)
            return (context_vector_shape, attention_weights_shape)
        
        return context_vector_shape
    
    def get_config(self):
        """
        获取层配置，用于模型序列化
        """
        config = super(BahdanauAttention, self).get_config()
        config.update({
            'units': self.units,
            'return_attention_weights': self.return_attention_weights
        })
        return config


class LuongAttention(layers.Layer):
    """
    Luong注意力机制（乘性注意力）
    
    公式: score(h_t, h_s) = h_t^T * W_a * h_s
    """
    
    def __init__(self,
                 units: int,
                 score_function: str = 'dot',
                 return_attention_weights: bool = False,
                 **kwargs):
        """
        初始化Luong注意力层
        
        Args:
            units: 注意力单元数
            score_function: 分数函数，可选 'dot', 'general', 'concat'
            return_attention_weights: 是否返回注意力权重
            **kwargs: 其他参数
        """
        super(LuongAttention, self).__init__(**kwargs)
        self.units = units
        self.score_function = score_function
        self.return_attention_weights = return_attention_weights
        
        if score_function == 'general':
            self.W = layers.Dense(units)
        elif score_function == 'concat':
            self.W1 = layers.Dense(units)
            self.W2 = layers.Dense(units)
            self.V = layers.Dense(1)
    
    def build(self, input_shape):
        """
        构建层
        """
        super(LuongAttention, self).build(input_shape)
    
    def call(self,
             query: tf.Tensor,
             values: tf.Tensor,
             mask: Optional[tf.Tensor] = None,
             training: bool = None) -> tf.Tensor:
        """
        前向传播
        
        Args:
            query: 查询向量，形状 (batch_size, query_features)
            values: 值向量，形状 (batch_size, sequence_length, value_features)
            mask: 掩码，形状 (batch_size, sequence_length)
            training: 是否训练模式
        
        Returns:
            上下文向量和（可选的）注意力权重
        """
        # 扩展query维度
        query_with_time_axis = tf.expand_dims(query, 1)
        
        # 计算注意力分数
        if self.score_function == 'dot':
            # 点积分数
            scores = tf.matmul(query_with_time_axis, values, transpose_b=True)
        elif self.score_function == 'general':
            # 一般化点积分数
            values_transformed = self.W(values)
            scores = tf.matmul(query_with_time_axis, values_transformed, transpose_b=True)
        elif self.score_function == 'concat':
            # 连接分数
            scores = self.V(tf.nn.tanh(
                self.W1(query_with_time_axis) + self.W2(values)
            ))
        else:
            raise ValueError(f"不支持的分数函数: {self.score_function}")
        
        # scores shape: (batch_size, 1, sequence_length)
        scores = tf.squeeze(scores, axis=1)  # (batch_size, sequence_length)
        
        # 应用掩码
        if mask is not None:
            scores = tf.where(mask, scores, -1e9)
        
        # 计算注意力权重
        attention_weights = tf.nn.softmax(scores, axis=-1)
        attention_weights = tf.expand_dims(attention_weights, 1)  # (batch_size, 1, sequence_length)
        
        # 计算上下文向量
        context_vector = tf.matmul(attention_weights, values)
        context_vector = tf.squeeze(context_vector, axis=1)  # (batch_size, value_features)
        
        if self.return_attention_weights:
            return context_vector, tf.squeeze(attention_weights, axis=1)
        return context_vector
    
    def compute_output_shape(self, input_shape):
        """
        计算输出形状
        
        Args:
            input_shape: 输入形状，是 (query_shape, values_shape) 的元组
                - query_shape: (batch_size, query_features)
                - values_shape: (batch_size, sequence_length, value_features)
        
        Returns:
            输出形状：
                - 如果 return_attention_weights=False: (batch_size, value_features)
                - 如果 return_attention_weights=True: ((batch_size, value_features), (batch_size, sequence_length))
        """
        if isinstance(input_shape, tuple):
            values_shape = input_shape[1]
            batch_size = values_shape[0]
            value_features = values_shape[2]
            sequence_length = values_shape[1]
        else:
            batch_size = input_shape[0]
            value_features = input_shape[2]
            sequence_length = input_shape[1]
        
        context_vector_shape = (batch_size, value_features)
        
        if self.return_attention_weights:
            # LuongAttention 的 attention_weights 被 squeeze 了，所以是 (batch_size, sequence_length)
            attention_weights_shape = (batch_size, sequence_length)
            return (context_vector_shape, attention_weights_shape)
        
        return context_vector_shape
    
    def get_config(self):
        """
        获取层配置
        """
        config = super(LuongAttention, self).get_config()
        config.update({
            'units': self.units,
            'score_function': self.score_function,
            'return_attention_weights': self.return_attention_weights
        })
        return config


class SelfAttention(layers.Layer):
    """
    自注意力机制
    
    用于序列内部的注意力计算，可以捕获长距离依赖关系
    """
    
    def __init__(self,
                 num_heads: int,
                 key_dim: int,
                 value_dim: Optional[int] = None,
                 dropout: float = 0.1,
                 return_attention_weights: bool = False,
                 **kwargs):
        """
        初始化自注意力层
        
        Args:
            num_heads: 注意力头数
            key_dim: 键的维度
            value_dim: 值的维度，默认为key_dim
            dropout: Dropout率
            return_attention_weights: 是否返回注意力权重
            **kwargs: 其他参数
        """
        super(SelfAttention, self).__init__(**kwargs)
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.value_dim = value_dim if value_dim is not None else key_dim
        self.dropout_rate = dropout
        self.return_attention_weights = return_attention_weights
        
        # 多头注意力层
        self.multi_head_attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=key_dim,
            value_dim=value_dim,
            dropout=dropout
        )
        
        # 层归一化
        self.layer_norm = layers.LayerNormalization(epsilon=1e-6)
        
        # Dropout层
        self.dropout = layers.Dropout(dropout)
    
    def build(self, input_shape):
        """
        构建层
        """
        super(SelfAttention, self).build(input_shape)
    
    def call(self,
             inputs: tf.Tensor,
             attention_mask: Optional[tf.Tensor] = None,
             training: bool = None,
             return_attention_scores: bool = False) -> tf.Tensor:
        """
        前向传播
        
        Args:
            inputs: 输入序列，形状 (batch_size, sequence_length, feature_dim)
            attention_mask: 注意力掩码
            training: 是否训练模式
            return_attention_scores: 是否返回注意力分数
        
        Returns:
            输出张量，形状与输入相同
        """
        # 自注意力：query, key, value 都是 inputs
        if self.return_attention_weights or return_attention_scores:
            attn_output, attention_weights = self.multi_head_attention(
                query=inputs,
                value=inputs,
                key=inputs,
                attention_mask=attention_mask,
                training=training,
                return_attention_scores=True
            )
        else:
            attn_output = self.multi_head_attention(
                query=inputs,
                value=inputs,
                key=inputs,
                attention_mask=attention_mask,
                training=training
            )
        
        # 应用dropout和残差连接
        attn_output = self.dropout(attn_output, training=training)
        output = self.layer_norm(inputs + attn_output)
        
        if self.return_attention_weights or return_attention_scores:
            return output, attention_weights
        return output
    
    def compute_output_shape(self, input_shape):
        """
        计算输出形状
        
        Args:
            input_shape: 输入形状 (batch_size, sequence_length, feature_dim)
        
        Returns:
            输出形状：
                - 如果 return_attention_weights=False: (batch_size, sequence_length, feature_dim)
                - 如果 return_attention_weights=True: ((batch_size, sequence_length, feature_dim), 
                                                       (batch_size, num_heads, sequence_length, sequence_length))
        """
        batch_size = input_shape[0]
        sequence_length = input_shape[1]
        feature_dim = input_shape[2]
        
        output_shape = (batch_size, sequence_length, feature_dim)
        
        if self.return_attention_weights:
            # MultiHeadAttention 返回的 attention_weights 形状是 (batch_size, num_heads, sequence_length, sequence_length)
            attention_weights_shape = (batch_size, self.num_heads, sequence_length, sequence_length)
            return (output_shape, attention_weights_shape)
        
        return output_shape
    
    def get_config(self):
        """
        获取层配置
        """
        config = super(SelfAttention, self).get_config()
        config.update({
            'num_heads': self.num_heads,
            'key_dim': self.key_dim,
            'value_dim': self.value_dim,
            'dropout': self.dropout_rate,
            'return_attention_weights': self.return_attention_weights
        })
        return config


class AttentionPooling(layers.Layer):
    """
    注意力池化层
    
    将序列通过注意力机制压缩为单个向量
    适用于序列分类/回归任务
    """
    
    def __init__(self,
                 hidden_units: int = 64,
                 return_attention_weights: bool = False,
                 **kwargs):
        """
        初始化注意力池化层
        
        Args:
            hidden_units: 隐藏层单元数
            return_attention_weights: 是否返回注意力权重
            **kwargs: 其他参数
        """
        super(AttentionPooling, self).__init__(**kwargs)
        self.hidden_units = hidden_units
        self.return_attention_weights = return_attention_weights
        
        # 注意力计算网络
        self.attention_net = tf.keras.Sequential([
            layers.Dense(hidden_units, activation='tanh'),
            layers.Dense(1, use_bias=False)
        ])
    
    def build(self, input_shape):
        """
        构建层
        """
        super(AttentionPooling, self).build(input_shape)
    
    def call(self,
             inputs: tf.Tensor,
             mask: Optional[tf.Tensor] = None,
             training: bool = None) -> tf.Tensor:
        """
        前向传播
        
        Args:
            inputs: 输入序列，形状 (batch_size, sequence_length, feature_dim)
            mask: 掩码，形状 (batch_size, sequence_length)
            training: 是否训练模式
        
        Returns:
            池化后的向量，形状 (batch_size, feature_dim)
        """
        # 计算注意力分数
        # e shape: (batch_size, sequence_length, 1)
        e = self.attention_net(inputs, training=training)
        
        # 应用掩码
        if mask is not None:
            mask = tf.expand_dims(mask, -1)  # (batch_size, sequence_length, 1)
            e = tf.where(mask, e, -1e9)
        
        # 计算注意力权重
        # alpha shape: (batch_size, sequence_length, 1)
        alpha = tf.nn.softmax(e, axis=1)
        
        # 计算加权和
        # output shape: (batch_size, feature_dim)
        output = tf.reduce_sum(alpha * inputs, axis=1)
        
        if self.return_attention_weights:
            return output, tf.squeeze(alpha, axis=-1)
        return output
    
    def compute_output_shape(self, input_shape):
        """
        计算输出形状
        
        Args:
            input_shape: 输入形状 (batch_size, sequence_length, feature_dim)
        
        Returns:
            输出形状：
                - 如果 return_attention_weights=False: (batch_size, feature_dim)
                - 如果 return_attention_weights=True: ((batch_size, feature_dim), (batch_size, sequence_length))
        """
        batch_size = input_shape[0]
        sequence_length = input_shape[1]
        feature_dim = input_shape[2]
        
        output_shape = (batch_size, feature_dim)
        
        if self.return_attention_weights:
            # attention_weights 被 squeeze 了，所以是 (batch_size, sequence_length)
            attention_weights_shape = (batch_size, sequence_length)
            return (output_shape, attention_weights_shape)
        
        return output_shape
    
    def get_config(self):
        """
        获取层配置
        """
        config = super(AttentionPooling, self).get_config()
        config.update({
            'hidden_units': self.hidden_units,
            'return_attention_weights': self.return_attention_weights
        })
        return config


class PositionAwareAttention(layers.Layer):
    """
    位置感知注意力机制
    
    考虑序列中每个位置的相对位置信息
    适用于基因组序列分析，因为位置信息对基因表达很重要
    """
    
    def __init__(self,
                 max_position: int = 2000,
                 position_embedding_dim: int = 64,
                 hidden_units: int = 64,
                 return_attention_weights: bool = False,
                 **kwargs):
        """
        初始化位置感知注意力层
        
        Args:
            max_position: 最大位置数
            position_embedding_dim: 位置嵌入维度
            hidden_units: 隐藏层单元数
            return_attention_weights: 是否返回注意力权重
            **kwargs: 其他参数
        """
        super(PositionAwareAttention, self).__init__(**kwargs)
        self.max_position = max_position
        self.position_embedding_dim = position_embedding_dim
        self.hidden_units = hidden_units
        self.return_attention_weights = return_attention_weights
        
        # 位置嵌入层
        self.position_embedding = layers.Embedding(
            input_dim=max_position,
            output_dim=position_embedding_dim
        )
        
        # 注意力计算网络
        self.attention_net = tf.keras.Sequential([
            layers.Dense(hidden_units, activation='tanh'),
            layers.Dense(1, use_bias=False)
        ])
    
    def build(self, input_shape):
        """
        构建层
        """
        super(PositionAwareAttention, self).build(input_shape)
    
    def call(self,
             inputs: tf.Tensor,
             mask: Optional[tf.Tensor] = None,
             training: bool = None) -> tf.Tensor:
        """
        前向传播
        
        Args:
            inputs: 输入序列，形状 (batch_size, sequence_length, feature_dim)
            mask: 掩码，形状 (batch_size, sequence_length)
            training: 是否训练模式
        
        Returns:
            输出张量
        """
        batch_size = tf.shape(inputs)[0]
        sequence_length = tf.shape(inputs)[1]
        
        # 创建位置索引
        # positions shape: (batch_size, sequence_length)
        positions = tf.range(sequence_length, dtype=tf.int32)
        positions = tf.expand_dims(positions, 0)
        positions = tf.tile(positions, [batch_size, 1])
        
        # 获取位置嵌入
        # pos_emb shape: (batch_size, sequence_length, position_embedding_dim)
        pos_emb = self.position_embedding(positions)
        
        # 拼接特征和位置嵌入
        # combined shape: (batch_size, sequence_length, feature_dim + position_embedding_dim)
        combined = tf.concat([inputs, pos_emb], axis=-1)
        
        # 计算注意力分数
        e = self.attention_net(combined, training=training)
        
        # 应用掩码
        if mask is not None:
            mask = tf.expand_dims(mask, -1)
            e = tf.where(mask, e, -1e9)
        
        # 计算注意力权重
        alpha = tf.nn.softmax(e, axis=1)
        
        # 计算加权和
        output = tf.reduce_sum(alpha * inputs, axis=1)
        
        if self.return_attention_weights:
            return output, tf.squeeze(alpha, axis=-1)
        return output
    
    def compute_output_shape(self, input_shape):
        """
        计算输出形状
        
        Args:
            input_shape: 输入形状 (batch_size, sequence_length, feature_dim)
        
        Returns:
            输出形状：
                - 如果 return_attention_weights=False: (batch_size, feature_dim)
                - 如果 return_attention_weights=True: ((batch_size, feature_dim), (batch_size, sequence_length))
        """
        batch_size = input_shape[0]
        sequence_length = input_shape[1]
        feature_dim = input_shape[2]
        
        output_shape = (batch_size, feature_dim)
        
        if self.return_attention_weights:
            # attention_weights 被 squeeze 了，所以是 (batch_size, sequence_length)
            attention_weights_shape = (batch_size, sequence_length)
            return (output_shape, attention_weights_shape)
        
        return output_shape
    
    def get_config(self):
        """
        获取层配置
        """
        config = super(PositionAwareAttention, self).get_config()
        config.update({
            'max_position': self.max_position,
            'position_embedding_dim': self.position_embedding_dim,
            'hidden_units': self.hidden_units,
            'return_attention_weights': self.return_attention_weights
        })
        return config
