"""
DNA-RNA转录预测模型 - 主程序入口
基于BiLSTM网络与注意力机制的基因转录效率预测系统

功能:
1. 模型训练（支持酵母菌基因组数据集）
2. DNA序列转录效率预测
3. 序列特征重要性分析
4. 人参皂苷合成路径优化设计
"""

import argparse
import sys
from pathlib import Path
from typing import Optional, Dict, Any

# 添加src目录到Python路径
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from src.config.settings import config
from src.utils.train_utils import Trainer, TrainingConfig
from src.utils.predict_utils import SequencePredictor
from src.utils.feature_analysis import FeatureImportanceAnalyzer, analyze_sequence_features
from src.utils.ginsenoside_optimization import GinsenosidePathwayOptimizer, optimize_ginsenoside_pathway


def run_training(args: argparse.Namespace) -> None:
    """
    运行模型训练
    
    Args:
        args: 命令行参数
    """
    print("=" * 60)
    print("DNA-RNA转录预测模型训练")
    print("=" * 60)
    
    # 创建训练配置
    train_config = TrainingConfig(
        sequence_length=args.sequence_length,
        embedding_dim=args.embedding_dim,
        lstm_units=[int(x) for x in args.lstm_units.split(',')],
        attention_type=args.attention_type,
        attention_units=args.attention_units,
        dense_units=[int(x) for x in args.dense_units.split(',')],
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.random_state,
        encoding_type=args.encoding_type,
        use_position_embedding=not args.no_position_embedding
    )
    
    # 创建训练器
    trainer = Trainer(
        config=train_config,
        output_dir=args.output_dir
    )
    
    # 运行完整训练流程
    results = trainer.run_full_training(
        sequence_file=args.sequence_file,
        expression_file=args.expression_file,
        num_samples=args.num_samples,
        verbose=args.verbose
    )
    
    print(f"\n训练完成!")
    print(f"模型保存路径: {results['model_path']}")
    print(f"输出目录: {results['output_dir']}")


def run_prediction(args: argparse.Namespace) -> None:
    """
    运行转录效率预测
    
    Args:
        args: 命令行参数
    """
    print("=" * 60)
    print("DNA序列转录效率预测")
    print("=" * 60)
    
    if not args.model_path:
        print("错误: 必须提供模型路径 (--model_path)")
        sys.exit(1)
    
    # 创建预测器
    predictor = SequencePredictor(
        model_path=args.model_path,
        sequence_length=args.sequence_length,
        encoding_type=args.encoding_type
    )
    
    # 根据输入类型进行预测
    if args.sequence:
        # 单个序列预测
        print(f"\n输入序列: {args.sequence[:50]}...")
        result = predictor.predict_single(
            sequence=args.sequence,
            return_attention=args.return_attention
        )
        
        print(f"\n预测结果:")
        print(f"  预测转录效率: {result['predicted_transcription_efficiency']:.4f}")
        print(f"  原始序列长度: {result['original_length']}")
        
        if args.return_attention and 'attention_weights' in result:
            print(f"  已获取注意力权重 (长度: {len(result['attention_weights'])})")
    
    elif args.fasta_file:
        # FASTA文件预测
        print(f"\n从FASTA文件预测: {args.fasta_file}")
        results_df = predictor.predict_from_fasta(
            fasta_file=args.fasta_file,
            return_attention=args.return_attention
        )
        
        print(f"\n预测完成，共 {len(results_df)} 条序列")
        
        # 保存结果
        if args.output_file:
            predictor.save_predictions(results_df, args.output_file, format='csv')
        else:
            # 打印前5条结果
            print("\n前5条预测结果:")
            print(results_df[['sequence_name', 'predicted_transcription_efficiency']].head())
    
    elif args.csv_file:
        # CSV文件预测
        print(f"\n从CSV文件预测: {args.csv_file}")
        results_df = predictor.predict_from_csv(
            csv_file=args.csv_file,
            sequence_column=args.sequence_column,
            name_column=args.name_column,
            return_attention=args.return_attention
        )
        
        print(f"\n预测完成，共 {len(results_df)} 条序列")
        
        # 保存结果
        if args.output_file:
            predictor.save_predictions(results_df, args.output_file, format='csv')
        else:
            # 打印前5条结果
            print("\n前5条预测结果:")
            print(results_df[['predicted_transcription_efficiency']].head())
    
    else:
        print("错误: 必须提供输入序列或文件 (--sequence, --fasta_file, 或 --csv_file)")
        sys.exit(1)


def run_feature_analysis(args: argparse.Namespace) -> None:
    """
    运行特征重要性分析
    
    Args:
        args: 命令行参数
    """
    print("=" * 60)
    print("序列特征重要性分析")
    print("=" * 60)
    
    if not args.model_path:
        print("错误: 必须提供模型路径 (--model_path)")
        sys.exit(1)
    
    if not args.sequence:
        print("错误: 必须提供输入序列 (--sequence)")
        sys.exit(1)
    
    # 运行分析
    result = analyze_sequence_features(
        sequence=args.sequence,
        model_path=args.model_path,
        output_dir=args.output_dir
    )
    
    print(f"\n分析完成!")
    print(f"预测转录效率: {result['predicted_transcription_efficiency']:.4f}")
    
    # 显示最重要的区域
    if 'top_important_regions' in result and result['top_important_regions']:
        print(f"\n前5个最重要的区域:")
        for i, region in enumerate(result['top_important_regions'][:5], 1):
            print(f"  {i}. 位置 {region['position']}: {region['sequence'][:15]}...")
            print(f"     综合重要性: {region['combined_importance']:.4f}")
    
    # 显示基序分析
    if 'motif_analysis' in result:
        print(f"\n已知调控基序分析:")
        for motif_name, motif_info in result['motif_analysis'].items():
            if motif_info['occurrences'] > 0:
                print(f"  {motif_name} ({motif_info['motif_sequence']}):")
                print(f"    出现次数: {motif_info['occurrences']}")
                print(f"    平均注意力: {motif_info['avg_motif_attention']:.4f}")


def run_optimization(args: argparse.Namespace) -> None:
    """
    运行人参皂苷合成路径优化
    
    Args:
        args: 命令行参数
    """
    print("=" * 60)
    print("人参皂苷合成路径优化设计")
    print("=" * 60)
    
    if not args.model_path and not args.skip_model:
        print("警告: 未提供模型路径，将使用示例数据进行演示")
        print("      若要使用实际预测模型，请提供 --model_path 参数")
    
    # 运行优化
    if args.model_path:
        report = optimize_ginsenoside_pathway(
            model_path=args.model_path,
            output_dir=args.output_dir
        )
    else:
        # 创建优化器进行演示
        optimizer = GinsenosidePathwayOptimizer()
        
        # 分析路径（不使用模型）
        print("\n分析人参皂苷合成路径...")
        print(f"路径包含 {len(optimizer.pathway_enzymes)} 个关键酶:")
        
        for enzyme_name, enzyme in optimizer.pathway_enzymes.items():
            print(f"  - {enzyme_name}: {enzyme.description[:50]}...")
        
        # 生成优化建议
        print("\n生成优化建议...")
        suggestions = [
            "1. HMGR (3-羟基-3-甲基戊二酰辅酶A还原酶) - MVA路径关键限速酶",
            "   建议: 优化启动子区域，增加TATA盒和CAAT盒元件",
            "",
            "2. SS (角鲨烯合酶) - 三萜骨架合成关键酶",
            "   建议: 考虑基因剂量优化，增加拷贝数",
            "",
            "3. CYP450家族酶 - 修饰酶",
            "   建议: 密码子优化以适应表达宿主"
        ]
        
        for s in suggestions:
            print(s)
        
        report = {
            'analysis_summary': {
                'total_enzymes_analyzed': len(optimizer.pathway_enzymes),
                'note': '演示模式 - 未使用实际模型预测'
            },
            'pathway_diagram': {
                'mva_pathway': ['HMGR', 'FPS'],
                'triterpene_synthesis': ['SS', 'SE', 'DS'],
                'modification': ['CYP716A47', 'CYP716A53v2', 'UGT71A27', 'UGT74AE2']
            }
        }
    
    print(f"\n优化设计完成!")
    print(f"输出目录: {args.output_dir}")


def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(
        description="DNA-RNA转录预测模型 - 基于BiLSTM与注意力机制",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 训练模型（使用合成数据）
  python main.py train --num_samples 2000 --epochs 50
  
  # 训练模型（使用真实数据）
  python main.py train --sequence_file data/sequences.fasta --expression_file data/expression.csv
  
  # 预测单个序列
  python main.py predict --model_path outputs/models/final_model --sequence "ATCGATCG..."
  
  # 从FASTA文件预测
  python main.py predict --model_path outputs/models/final_model --fasta_file input.fasta --output_file results.csv
  
  # 特征重要性分析
  python main.py analyze --model_path outputs/models/final_model --sequence "ATCGATCG..."
  
  # 人参皂苷路径优化
  python main.py optimize --model_path outputs/models/final_model
        """
    )
    
    # 子命令解析器
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    # 训练命令
    train_parser = subparsers.add_parser('train', help='训练模型')
    train_parser.add_argument('--sequence_file', type=str, default=None,
                              help='序列文件路径（FASTA/CSV格式）')
    train_parser.add_argument('--expression_file', type=str, default=None,
                              help='表达量文件路径')
    train_parser.add_argument('--num_samples', type=int, default=1000,
                              help='合成数据样本数（默认: 1000）')
    train_parser.add_argument('--sequence_length', type=int, default=1000,
                              help='序列长度（默认: 1000）')
    train_parser.add_argument('--embedding_dim', type=int, default=64,
                              help='嵌入维度（默认: 64）')
    train_parser.add_argument('--lstm_units', type=str, default='128,64',
                              help='LSTM层单元数，逗号分隔（默认: 128,64）')
    train_parser.add_argument('--attention_type', type=str, default='attention_pooling',
                              choices=['bahdanau', 'luong', 'self_attention', 'attention_pooling', 'position_aware'],
                              help='注意力类型（默认: attention_pooling）')
    train_parser.add_argument('--attention_units', type=int, default=64,
                              help='注意力单元数（默认: 64）')
    train_parser.add_argument('--dense_units', type=str, default='128,64',
                              help='全连接层单元数，逗号分隔（默认: 128,64）')
    train_parser.add_argument('--learning_rate', type=float, default=1e-3,
                              help='学习率（默认: 0.001）')
    train_parser.add_argument('--batch_size', type=int, default=32,
                              help='批次大小（默认: 32）')
    train_parser.add_argument('--epochs', type=int, default=100,
                              help='最大训练轮数（默认: 100）')
    train_parser.add_argument('--patience', type=int, default=15,
                              help='早停耐心值（默认: 15）')
    train_parser.add_argument('--test_size', type=float, default=0.2,
                              help='测试集比例（默认: 0.2）')
    train_parser.add_argument('--val_size', type=float, default=0.1,
                              help='验证集比例（默认: 0.1）')
    train_parser.add_argument('--random_state', type=int, default=42,
                              help='随机种子（默认: 42）')
    train_parser.add_argument('--encoding_type', type=str, default='onehot',
                              choices=['onehot', 'integer'],
                              help='编码类型（默认: onehot）')
    train_parser.add_argument('--no_position_embedding', action='store_true',
                              help='不使用位置嵌入')
    train_parser.add_argument('--output_dir', type=str, default='./outputs',
                              help='输出目录（默认: ./outputs）')
    train_parser.add_argument('--verbose', type=int, default=1,
                              choices=[0, 1, 2],
                              help='日志详细程度（默认: 1）')
    
    # 预测命令
    predict_parser = subparsers.add_parser('predict', help='预测转录效率')
    predict_parser.add_argument('--model_path', type=str, required=True,
                                help='模型路径')
    predict_parser.add_argument('--sequence', type=str, default=None,
                                help='单个DNA序列')
    predict_parser.add_argument('--fasta_file', type=str, default=None,
                                help='FASTA格式序列文件')
    predict_parser.add_argument('--csv_file', type=str, default=None,
                                help='CSV格式序列文件')
    predict_parser.add_argument('--sequence_column', type=str, default='sequence',
                                help='CSV文件中序列列名（默认: sequence）')
    predict_parser.add_argument('--name_column', type=str, default=None,
                                help='CSV文件中名称列名（可选）')
    predict_parser.add_argument('--sequence_length', type=int, default=1000,
                                help='序列长度（默认: 1000）')
    predict_parser.add_argument('--encoding_type', type=str, default='onehot',
                                choices=['onehot', 'integer'],
                                help='编码类型（默认: onehot）')
    predict_parser.add_argument('--return_attention', action='store_true',
                                help='返回注意力权重')
    predict_parser.add_argument('--output_file', type=str, default=None,
                                help='输出结果文件路径')
    
    # 分析命令
    analyze_parser = subparsers.add_parser('analyze', help='特征重要性分析')
    analyze_parser.add_argument('--model_path', type=str, required=True,
                                help='模型路径')
    analyze_parser.add_argument('--sequence', type=str, required=True,
                                help='DNA序列')
    analyze_parser.add_argument('--window_size', type=int, default=50,
                                help='分析窗口大小（默认: 50）')
    analyze_parser.add_argument('--output_dir', type=str, default='./outputs/analysis',
                                help='输出目录（默认: ./outputs/analysis）')
    
    # 优化命令
    optimize_parser = subparsers.add_parser('optimize', help='人参皂苷路径优化')
    optimize_parser.add_argument('--model_path', type=str, default=None,
                                 help='模型路径（可选，用于实际预测）')
    optimize_parser.add_argument('--skip_model', action='store_true',
                                 help='跳过模型加载，使用演示模式')
    optimize_parser.add_argument('--expression_threshold', type=float, default=0.3,
                                 help='瓶颈识别表达量阈值（默认: 0.3）')
    optimize_parser.add_argument('--output_dir', type=str, default='./outputs/optimization',
                                 help='输出目录（默认: ./outputs/optimization）')
    
    # 解析参数
    args = parser.parse_args()
    
    # 根据子命令执行相应功能
    if args.command == 'train':
        run_training(args)
    elif args.command == 'predict':
        run_prediction(args)
    elif args.command == 'analyze':
        run_feature_analysis(args)
    elif args.command == 'optimize':
        run_optimization(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
