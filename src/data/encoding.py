"""
DNA序列编码模块
提供多种DNA序列编码方法，用于将核苷酸序列转换为神经网络可处理的数值表示
"""

import numpy as np
from typing import List, Dict, Union, Optional
from abc import ABC, abstractmethod


class DNAEncoder(ABC):
    """
    DNA序列编码器抽象基类
    """
    
    def __init__(self):
        self.nucleotides = ['A', 'T', 'C', 'G']
        self.nucleotide_to_idx = {n: i for i, n in enumerate(self.nucleotides)}
        self.idx_to_nucleotide = {i: n for i, n in enumerate(self.nucleotides)}
    
    @abstractmethod
    def encode(self, sequence: str) -> np.ndarray:
        """
        编码单个DNA序列
        
        Args:
            sequence: DNA序列字符串，由A、T、C、G组成
            
        Returns:
            编码后的numpy数组
        """
        pass
    
    @abstractmethod
    def decode(self, encoded: np.ndarray) -> str:
        """
        解码编码后的表示为DNA序列
        
        Args:
            encoded: 编码后的numpy数组
            
        Returns:
            DNA序列字符串
        """
        pass
    
    def encode_batch(self, sequences: List[str], padding: bool = True, 
                     max_len: Optional[int] = None) -> np.ndarray:
        """
        批量编码DNA序列
        
        Args:
            sequences: DNA序列列表
            padding: 是否进行填充
            max_len: 最大长度，用于填充
            
        Returns:
            批量编码后的numpy数组
        """
        encoded_sequences = [self.encode(seq) for seq in sequences]
        
        if padding:
            if max_len is None:
                max_len = max(len(seq) for seq in sequences)
            
            padded_sequences = []
            for seq in encoded_sequences:
                if len(seq) < max_len:
                    padded = np.pad(seq, 
                                   ((0, max_len - len(seq)), (0, 0)) 
                                   if len(seq.shape) > 1 else 
                                   (0, max_len - len(seq)),
                                   mode='constant')
                    padded_sequences.append(padded)
                else:
                    padded_sequences.append(seq[:max_len])
            
            return np.array(padded_sequences)
        
        return np.array(encoded_sequences, dtype=object)
    
    @property
    def vocab_size(self) -> int:
        """
        词汇表大小
        
        Returns:
            核苷酸种类数
        """
        return len(self.nucleotides)


class OneHotEncoder(DNAEncoder):
    """
    One-Hot编码器
    将每个核苷酸编码为4维的one-hot向量
    """
    
    def __init__(self):
        super().__init__()
        self.one_hot_matrix = np.eye(4, dtype=np.float32)
    
    def encode(self, sequence: str) -> np.ndarray:
        """
        One-Hot编码DNA序列
        
        Args:
            sequence: DNA序列字符串
            
        Returns:
            shape为 (sequence_length, 4) 的numpy数组
        """
        sequence = sequence.upper()
        encoded = np.zeros((len(sequence), 4), dtype=np.float32)
        
        for i, nucleotide in enumerate(sequence):
            if nucleotide in self.nucleotide_to_idx:
                idx = self.nucleotide_to_idx[nucleotide]
                encoded[i, idx] = 1.0
            else:
                # 对于未知核苷酸，使用均匀分布
                encoded[i, :] = 0.25
        
        return encoded
    
    def decode(self, encoded: np.ndarray) -> str:
        """
        解码One-Hot编码为DNA序列
        
        Args:
            encoded: shape为 (sequence_length, 4) 的numpy数组
            
        Returns:
            DNA序列字符串
        """
        indices = np.argmax(encoded, axis=1)
        return ''.join([self.idx_to_nucleotide[idx] for idx in indices])


class KmerEncoder(DNAEncoder):
    """
    K-mer编码器
    将DNA序列编码为k-mer频率向量
    """
    
    def __init__(self, k: int = 3):
        """
        初始化K-mer编码器
        
        Args:
            k: k-mer的长度
        """
        super().__init__()
        self.k = k
        self.kmer_to_idx = self._generate_kmers()
    
    def _generate_kmers(self) -> Dict[str, int]:
        """
        生成所有可能的k-mer
        
        Returns:
            k-mer到索引的映射字典
        """
        from itertools import product
        
        kmers = [''.join(p) for p in product(self.nucleotides, repeat=self.k)]
        return {kmer: i for i, kmer in enumerate(kmers)}
    
    def encode(self, sequence: str) -> np.ndarray:
        """
        K-mer频率编码
        
        Args:
            sequence: DNA序列字符串
            
        Returns:
            shape为 (4^k,) 的numpy数组，表示k-mer频率
        """
        sequence = sequence.upper()
        kmer_counts = np.zeros(len(self.kmer_to_idx), dtype=np.float32)
        
        total_kmers = max(0, len(sequence) - self.k + 1)
        
        if total_kmers == 0:
            return kmer_counts
        
        for i in range(total_kmers):
            kmer = sequence[i:i+self.k]
            if kmer in self.kmer_to_idx:
                kmer_counts[self.kmer_to_idx[kmer]] += 1.0
        
        # 归一化
        kmer_counts /= total_kmers
        
        return kmer_counts
    
    def decode(self, encoded: np.ndarray) -> str:
        """
        K-mer编码不支持直接解码，抛出异常
        
        Raises:
            NotImplementedError: K-mer编码不支持解码
        """
        raise NotImplementedError("K-mer编码不支持直接解码")
    
    @property
    def vocab_size(self) -> int:
        """
        K-mer词汇表大小
        
        Returns:
            4^k
        """
        return 4 ** self.k


class IntegerEncoder(DNAEncoder):
    """
    整数编码器
    将每个核苷酸编码为一个整数索引
    """
    
    def __init__(self):
        super().__init__()
    
    def encode(self, sequence: str) -> np.ndarray:
        """
        整数编码DNA序列
        
        Args:
            sequence: DNA序列字符串
            
        Returns:
            shape为 (sequence_length,) 的numpy数组，包含整数索引
        """
        sequence = sequence.upper()
        encoded = np.zeros(len(sequence), dtype=np.int32)
        
        for i, nucleotide in enumerate(sequence):
            if nucleotide in self.nucleotide_to_idx:
                encoded[i] = self.nucleotide_to_idx[nucleotide]
            else:
                # 未知核苷酸使用特殊值
                encoded[i] = 4  # 表示N或其他未知
        
        return encoded
    
    def decode(self, encoded: np.ndarray) -> str:
        """
        解码整数编码为DNA序列
        
        Args:
            encoded: shape为 (sequence_length,) 的numpy数组
            
        Returns:
            DNA序列字符串
        """
        decoded = []
        for idx in encoded:
            if idx in self.idx_to_nucleotide:
                decoded.append(self.idx_to_nucleotide[idx])
            else:
                decoded.append('N')  # 未知核苷酸
        
        return ''.join(decoded)


class SequenceEncoder:
    """
    组合编码器
    支持多种编码方式的组合和选择
    """
    
    def __init__(self, encoding_type: str = 'onehot', **kwargs):
        """
        初始化序列编码器
        
        Args:
            encoding_type: 编码类型，可选 'onehot', 'kmer', 'integer'
            **kwargs: 传递给具体编码器的参数
        """
        self.encoding_type = encoding_type
        
        if encoding_type == 'onehot':
            self.encoder = OneHotEncoder()
        elif encoding_type == 'kmer':
            k = kwargs.get('k', 3)
            self.encoder = KmerEncoder(k=k)
        elif encoding_type == 'integer':
            self.encoder = IntegerEncoder()
        else:
            raise ValueError(f"不支持的编码类型: {encoding_type}")
    
    def encode(self, sequence: str) -> np.ndarray:
        """
        编码单个DNA序列
        
        Args:
            sequence: DNA序列字符串
            
        Returns:
            编码后的numpy数组
        """
        return self.encoder.encode(sequence)
    
    def encode_batch(self, sequences: List[str], padding: bool = True,
                     max_len: Optional[int] = None) -> np.ndarray:
        """
        批量编码DNA序列
        
        Args:
            sequences: DNA序列列表
            padding: 是否填充
            max_len: 最大长度
            
        Returns:
            批量编码后的numpy数组
        """
        return self.encoder.encode_batch(sequences, padding, max_len)
    
    def decode(self, encoded: np.ndarray) -> str:
        """
        解码编码后的表示
        
        Args:
            encoded: 编码后的numpy数组
            
        Returns:
            DNA序列字符串
        """
        return self.encoder.decode(encoded)
    
    @property
    def feature_dim(self) -> int:
        """
        特征维度
        
        Returns:
            编码后的特征维度
        """
        if self.encoding_type == 'onehot':
            return 4
        elif self.encoding_type == 'kmer':
            return self.encoder.vocab_size
        elif self.encoding_type == 'integer':
            return 1  # 整数编码是标量
        else:
            return 0
