"""
数据集处理模块
负责酵母菌基因组数据的加载、预处理和数据集构建
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Union
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import re

from .encoding import SequenceEncoder


class YeastDataset:
    """
    酵母菌基因组数据集类
    负责加载和处理酵母菌基因组数据
    """
    
    def __init__(self, data_dir: Optional[str] = None):
        """
        初始化酵母菌数据集
        
        Args:
            data_dir: 数据目录路径，如果不指定则使用默认路径
        """
        if data_dir is None:
            # 使用默认数据目录
            self.data_dir = Path(__file__).parent.parent.parent / "data"
        else:
            self.data_dir = Path(data_dir)
        
        self.raw_data_dir = self.data_dir / "raw"
        self.processed_data_dir = self.data_dir / "processed"
        
        # 确保目录存在
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        
        # 存储数据
        self.sequences: Optional[List[str]] = None
        self.expression_levels: Optional[np.ndarray] = None
        self.gene_names: Optional[List[str]] = None
        self.annotations: Optional[Dict] = None
        
        # 特征缩放器
        self.scaler = None
    
    def load_from_files(self, 
                        sequence_file: str,
                        expression_file: str,
                        file_format: str = 'fasta') -> None:
        """
        从文件加载数据
        
        Args:
            sequence_file: 序列文件路径
            expression_file: 表达量文件路径
            file_format: 文件格式，支持 'fasta', 'csv', 'tsv'
        """
        sequence_path = Path(sequence_file)
        expression_path = Path(expression_file)
        
        if not sequence_path.exists():
            raise FileNotFoundError(f"序列文件不存在: {sequence_file}")
        if not expression_path.exists():
            raise FileNotFoundError(f"表达量文件不存在: {expression_file}")
        
        # 加载序列
        if file_format == 'fasta':
            self._load_fasta_sequences(sequence_path)
        elif file_format in ['csv', 'tsv']:
            self._load_csv_sequences(sequence_path, file_format)
        else:
            raise ValueError(f"不支持的文件格式: {file_format}")
        
        # 加载表达量数据
        self._load_expression_data(expression_path)
        
        # 验证数据匹配
        self._validate_data()
    
    def _load_fasta_sequences(self, file_path: Path) -> None:
        """
        从FASTA文件加载序列
        
        Args:
            file_path: FASTA文件路径
        """
        try:
            from Bio import SeqIO
        except ImportError:
            raise ImportError("需要安装Biopython来处理FASTA文件: pip install biopython")
        
        sequences = []
        gene_names = []
        
        for record in SeqIO.parse(file_path, 'fasta'):
            sequences.append(str(record.seq).upper())
            gene_names.append(record.id)
        
        self.sequences = sequences
        self.gene_names = gene_names
        
        print(f"从FASTA文件加载了 {len(sequences)} 条序列")
    
    def _load_csv_sequences(self, file_path: Path, file_format: str) -> None:
        """
        从CSV/TSV文件加载序列
        
        Args:
            file_path: CSV/TSV文件路径
            file_format: 'csv' 或 'tsv'
        """
        sep = ',' if file_format == 'csv' else '\t'
        df = pd.read_csv(file_path, sep=sep)
        
        # 假设CSV包含 'sequence' 和 'gene_name' 列
        if 'sequence' not in df.columns:
            raise ValueError("CSV文件必须包含 'sequence' 列")
        
        self.sequences = df['sequence'].str.upper().tolist()
        
        if 'gene_name' in df.columns:
            self.gene_names = df['gene_name'].tolist()
        else:
            self.gene_names = [f"gene_{i}" for i in range(len(self.sequences))]
        
        print(f"从CSV文件加载了 {len(self.sequences)} 条序列")
    
    def _load_expression_data(self, file_path: Path) -> None:
        """
        加载表达量数据
        
        Args:
            file_path: 表达量文件路径
        """
        # 尝试读取为CSV/TSV
        try:
            if file_path.suffix == '.tsv' or file_path.name.endswith('.tsv'):
                df = pd.read_csv(file_path, sep='\t')
            else:
                df = pd.read_csv(file_path)
            
            # 查找表达量列
            expression_cols = ['expression', 'expression_level', 'rna_expression', 
                              'transcript_level', 'rpkm', 'fpkm', 'tpm']
            
            expression_col = None
            for col in expression_cols:
                if col in df.columns:
                    expression_col = col
                    break
            
            if expression_col is None:
                # 如果没有找到标准列名，尝试使用数值列
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    expression_col = numeric_cols[0]
                else:
                    raise ValueError("无法在文件中找到表达量数据")
            
            self.expression_levels = df[expression_col].values.astype(np.float32)
            
            # 检查是否有基因名称列用于匹配
            if 'gene_name' in df.columns and self.gene_names is not None:
                # 验证基因名称匹配
                file_gene_names = df['gene_name'].tolist()
                if set(file_gene_names) != set(self.gene_names):
                    print("警告: 基因名称不完全匹配")
            
            print(f"加载了 {len(self.expression_levels)} 个表达量值")
            
        except Exception as e:
            print(f"加载表达量文件时出错: {e}")
            raise
    
    def _validate_data(self) -> None:
        """
        验证数据一致性
        """
        if self.sequences is None or self.expression_levels is None:
            raise ValueError("序列数据或表达量数据未加载")
        
        if len(self.sequences) != len(self.expression_levels):
            raise ValueError(
                f"序列数量 ({len(self.sequences)}) 与表达量数量 ({len(self.expression_levels)}) 不匹配"
            )
    
    def generate_synthetic_data(self, 
                                 num_samples: int = 1000,
                                 sequence_length: int = 1000,
                                 include_motifs: bool = True) -> None:
        """
        生成合成酵母菌基因组数据（用于测试和演示）
        
        Args:
            num_samples: 样本数量
            sequence_length: 序列长度
            include_motifs: 是否包含已知的转录因子结合位点
        """
        np.random.seed(42)
        
        nucleotides = ['A', 'T', 'C', 'G']
        sequences = []
        expression_levels = []
        
        # 已知的酵母转录因子结合位点和相关表达模式
        # TATA盒通常位于转录起始位点上游25-30bp处
        tata_motif = 'TATAAA'
        # CAAT盒
        caat_motif = 'CCAAT'
        # GC盒
        gc_motif = 'GGGCGG'
        
        for i in range(num_samples):
            # 生成随机序列
            seq = ''.join(np.random.choice(nucleotides, sequence_length))
            
            base_expression = 0.5
            motif_count = 0
            
            if include_motifs:
                # 随机插入调控元件并调整表达量
                seq_list = list(seq)
                
                # TATA盒 - 强正调控
                if np.random.random() > 0.3:
                    pos = np.random.randint(20, 50)
                    if pos + len(tata_motif) <= sequence_length:
                        for j, nt in enumerate(tata_motif):
                            seq_list[pos + j] = nt
                        base_expression *= 1.8
                        motif_count += 1
                
                # CAAT盒 - 中等正调控
                if np.random.random() > 0.4:
                    pos = np.random.randint(60, 100)
                    if pos + len(caat_motif) <= sequence_length:
                        for j, nt in enumerate(caat_motif):
                            seq_list[pos + j] = nt
                        base_expression *= 1.5
                        motif_count += 1
                
                # GC盒 - 正调控
                if np.random.random() > 0.5:
                    pos = np.random.randint(100, 200)
                    if pos + len(gc_motif) <= sequence_length:
                        for j, nt in enumerate(gc_motif):
                            seq_list[pos + j] = nt
                        base_expression *= 1.3
                        motif_count += 1
                
                seq = ''.join(seq_list)
            
            # 添加GC含量影响
            gc_content = (seq.count('G') + seq.count('C')) / len(seq)
            # GC含量在40-60%时表达较高
            gc_effect = np.exp(-5 * (gc_content - 0.5) ** 2)
            base_expression *= gc_effect
            
            # 添加随机噪声
            noise = np.random.normal(0, 0.1)
            final_expression = np.clip(base_expression + noise, 0, 1)
            
            sequences.append(seq)
            expression_levels.append(final_expression)
        
        self.sequences = sequences
        self.expression_levels = np.array(expression_levels, dtype=np.float32)
        self.gene_names = [f"synthetic_gene_{i:04d}" for i in range(num_samples)]
        
        print(f"生成了 {num_samples} 条合成酵母基因组序列")
        print(f"表达量范围: [{self.expression_levels.min():.3f}, {self.expression_levels.max():.3f}]")
    
    def preprocess_sequences(self, 
                             encoder_type: str = 'onehot',
                             max_length: Optional[int] = None,
                             padding: bool = True) -> np.ndarray:
        """
        预处理序列数据
        
        Args:
            encoder_type: 编码类型，可选 'onehot', 'kmer', 'integer'
            max_length: 最大序列长度，用于裁剪和填充
            padding: 是否进行填充
        
        Returns:
            编码后的序列特征
        """
        if self.sequences is None:
            raise ValueError("序列数据未加载")
        
        # 确定最大长度
        if max_length is None:
            max_length = max(len(seq) for seq in self.sequences)
        
        # 截断过长的序列
        truncated_sequences = [seq[:max_length] for seq in self.sequences]
        
        # 创建编码器
        encoder = SequenceEncoder(encoding_type=encoder_type)
        
        # 编码
        encoded = encoder.encode_batch(truncated_sequences, padding=padding, max_len=max_length)
        
        print(f"序列预处理完成，编码后形状: {encoded.shape}")
        
        return encoded
    
    def preprocess_expression(self, 
                              scaling: str = 'minmax') -> np.ndarray:
        """
        预处理表达量数据
        
        Args:
            scaling: 缩放方式，可选 'minmax', 'standard', 'none'
        
        Returns:
            预处理后的表达量数据
        """
        if self.expression_levels is None:
            raise ValueError("表达量数据未加载")
        
        expression = self.expression_levels.reshape(-1, 1)
        
        if scaling == 'minmax':
            self.scaler = MinMaxScaler(feature_range=(0, 1))
            scaled = self.scaler.fit_transform(expression)
        elif scaling == 'standard':
            self.scaler = StandardScaler()
            scaled = self.scaler.fit_transform(expression)
        elif scaling == 'none':
            self.scaler = None
            scaled = expression
        else:
            raise ValueError(f"不支持的缩放方式: {scaling}")
        
        return scaled.flatten()
    
    def split_dataset(self, 
                      test_size: float = 0.2,
                      val_size: float = 0.1,
                      random_state: int = 42,
                      shuffle: bool = True) -> Tuple:
        """
        划分数据集
        
        Args:
            test_size: 测试集比例
            val_size: 验证集比例（相对于训练集）
            random_state: 随机种子
            shuffle: 是否打乱数据
        
        Returns:
            (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        if self.sequences is None or self.expression_levels is None:
            raise ValueError("数据未加载")
        
        # 首先获取编码后的特征
        X = self.preprocess_sequences()
        y = self.preprocess_expression()
        
        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, shuffle=shuffle
        )
        
        # 划分训练集和验证集
        val_actual_size = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_actual_size, 
            random_state=random_state, shuffle=shuffle
        )
        
        print(f"数据集划分完成:")
        print(f"  训练集: {len(X_train)} 样本")
        print(f"  验证集: {len(X_val)} 样本")
        print(f"  测试集: {len(X_test)} 样本")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def save_processed_data(self, output_dir: Optional[str] = None) -> None:
        """
        保存处理后的数据
        
        Args:
            output_dir: 输出目录
        """
        if output_dir is None:
            output_dir = self.processed_data_dir
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存序列数据
        if self.sequences is not None:
            seq_df = pd.DataFrame({
                'gene_name': self.gene_names,
                'sequence': self.sequences
            })
            seq_df.to_csv(output_dir / 'sequences.csv', index=False)
        
        # 保存表达量数据
        if self.expression_levels is not None:
            expr_df = pd.DataFrame({
                'gene_name': self.gene_names,
                'expression_level': self.expression_levels
            })
            expr_df.to_csv(output_dir / 'expression_levels.csv', index=False)
        
        print(f"处理后的数据已保存到: {output_dir}")
    
    def inverse_transform_expression(self, scaled_values: np.ndarray) -> np.ndarray:
        """
        逆转换表达量值（从缩放后的值恢复原始值）
        
        Args:
            scaled_values: 缩放后的表达量值
        
        Returns:
            原始表达量值
        """
        if self.scaler is None:
            return scaled_values
        
        return self.scaler.inverse_transform(scaled_values.reshape(-1, 1)).flatten()
    
    @property
    def num_samples(self) -> int:
        """
        样本数量
        
        Returns:
            样本数量
        """
        return len(self.sequences) if self.sequences is not None else 0
    
    @property
    def max_sequence_length(self) -> int:
        """
        最大序列长度
        
        Returns:
            最大序列长度
        """
        if self.sequences is None:
            return 0
        return max(len(seq) for seq in self.sequences)
