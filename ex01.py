# ==============================================
# 实验1：粤港澳大湾区数据要素流动完整分析代码
# 功能：数据加载→预处理→探索性分析→结果保存
# 修复点：调整函数参数顺序（非默认参数在前，默认参数在后）
# 环境：Python 3.6+，scikit-learn 0.20.0+
# ==============================================
# 1. 基础库导入
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
import os

# 2. 机器学习库导入（关键修复：启用实验性模块）
from sklearn.experimental import enable_iterative_imputer  # 启用 IterativeImputer（必须在导入前）
from sklearn.impute import IterativeImputer  # 导入多重插补模块
from sklearn.preprocessing import StandardScaler  # 导入标准化模块

# 3. 全局设置
warnings.filterwarnings('ignore')  # 忽略无关警告
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']  # 解决中文显示乱码
plt.rcParams['axes.unicode_minus'] = False  # 解决


# --------------------------
# 模块0：创建保存目录（确保路径存在）
# --------------------------
def create_save_dir(save_root="processed_data"):
    """创建分类保存目录，返回目录路径字典"""
    dirs = {
        "main": save_root,
        "clean_data": os.path.join(save_root, "clean_data"),  # 清洁数据
        "intermediate": os.path.join(save_root, "intermediate"),  # 中间结果
        "figures": os.path.join(save_root, "figures")  # 可视化图片
    }

    # 创建目录（不存在则创建）
    for dir_path in dirs.values():
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
            print(f"📂 创建目录：{dir_path}")

    print("=" * 70)
    print("📁 模块0：数据保存目录初始化完成")
    print(f"根目录：{os.path.abspath(save_root)}")
    print("=" * 70)
    return dirs


# --------------------------
# 模块1：数据加载与整合（主数据+OD矩阵）
# --------------------------
def load_main_data(file_path="main_data_advanced.csv"):
    """加载主数据集（含11城市多维度指标）"""
    try:
        df = pd.read_csv(file_path, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(file_path, encoding='gbk')  # 兼容中文编码

    print("=" * 70)
    print("📥 模块1：数据加载完成")
    print("=" * 70)
    print(f"原始数据形状：{df.shape}（样本数×指标数）")
    print(f"时间范围：{df['年份'].min()}-{df['年份'].max()}（共{df['年份'].nunique()}年）")
    print(f"覆盖城市：{df['城市'].nunique()}个（{', '.join(df['城市'].unique())}）")
    return df


def load_od_data(file_path="od_matrix.csv"):
    """加载OD矩阵数据（城市间数据流动关系）"""
    try:
        od_df = pd.read_csv(file_path, encoding='utf-8')
    except UnicodeDecodeError:
        od_df = pd.read_csv(file_path, encoding='gbk')

    core_cols = ['年份', '起点城市', '终点城市', '数据传输量_TB', 'API调用频次_万次']
    od_df = od_df[core_cols].copy()
    print(f"OD矩阵数据形状：{od_df.shape}（流动关系数×指标数）")
    print(f"OD矩阵时间范围：{od_df['年份'].min()}-{od_df['年份'].max()}")
    return od_df


def integrate_data(main_df, od_df):
    """整合主数据与OD矩阵，新增“总数据流出量_TB”指标"""
    # 按年份+起点城市汇总数据流出量
    city_outflow = od_df.groupby(['年份', '起点城市'])['数据传输量_TB'].sum().reset_index()
    city_outflow.columns = ['年份', '城市', '总数据流出量_TB']

    # 关联到主数据（双关键字：城市+年份）
    main_df_integrated = pd.merge(
        main_df,
        city_outflow,
        on=['城市', '年份'],
        how='left'
    )

    print(f"✅ 数据整合完成 | 新增指标：总数据流出量_TB | 整合后数据形状：{main_df_integrated.shape}")
    print("=" * 70)
    return main_df_integrated


# --------------------------
# 模块2：缺失值处理（多重插补法）
# --------------------------
def handle_missing_values(df):
    """处理数值型指标缺失值，返回清洁数据"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    missing_stats = df[numeric_cols].isnull().sum()
    missing_stats = missing_stats[missing_stats > 0]

    print("\n" + "=" * 70)
    print("🔧 模块2：缺失值处理")
    print("=" * 70)

    if len(missing_stats) == 0:
        print("✅ 无缺失值，无需处理")
        print("=" * 70)
        return df

    # 打印缺失值统计
    print("缺失值统计：")
    for col, count in missing_stats.items():
        missing_pct = (count / len(df)) * 100
        print(f"  {col:20s}: {count:3d}个（{missing_pct:5.1f}%）")

    # 多重插补（MICE）
    imputer = IterativeImputer(random_state=42, max_iter=10)
    df[numeric_cols] = imputer.fit_transform(df[numeric_cols])

    print(f"\n✅ 缺失值处理完成（多重插补法）")
    print("=" * 70)
    return df


# --------------------------
# 模块3：异常值检测与处理（IQR+Winsorize）
# --------------------------
def detect_and_handle_outliers(df):
    """检测并处理异常值，返回清洁数据"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    outlier_records = {}

    print("\n" + "=" * 70)
    print("🔍 模块3：异常值检测与处理")
    print("=" * 70)

    # IQR法检测异常值
    for col in numeric_cols:
        data = df[col]
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = data[(data < lower_bound) | (data > upper_bound)]
        if len(outliers) > 0:
            outlier_pct = (len(outliers) / len(data)) * 100
            outlier_records[col] = {
                '异常值数量': len(outliers),
                '异常值比例(%)': round(outlier_pct, 2),
                '正常范围': f"[{lower_bound:.2f}, {upper_bound:.2f}]"
            }

    if not outlier_records:
        print("✅ 未检测到显著异常值（IQR法，阈值1.5）")
        print("=" * 70)
        return df

    # 打印异常值结果
    print("异常值检测结果（IQR法）：")
    for col, info in outlier_records.items():
        print(f"  {col:20s}: {info['异常值数量']:3d}个（{info['异常值比例(%)']:5.2f}%），正常范围{info['正常范围']}")

    # Winsorize缩尾处理（1%-99%分位数）
    for col in outlier_records.keys():
        lower_limit = df[col].quantile(0.01)
        upper_limit = df[col].quantile(0.99)
        df[col] = df[col].clip(lower=lower_limit, upper=upper_limit)

    print(f"\n✅ 异常值处理完成（Winsorize缩尾：1%-99%分位数）")
    print("=" * 70)
    return df


# --------------------------
# 模块4：数据标准化（Z-score）
# --------------------------
def normalize_data(df, exclude_cols=['城市', '年份', '城市代码']):
    """对数值型指标标准化，返回标准化数据、缩放器及标准化指标列表"""
    numeric_cols = [col for col in df.select_dtypes(include=[np.number]).columns
                    if col not in exclude_cols]

    if len(numeric_cols) == 0:
        print("\n⚠️  无可用数值列，无需标准化")
        return df, None, numeric_cols

    # Z-score标准化
    scaler = StandardScaler()
    df_scaled = df.copy()
    df_scaled[numeric_cols] = scaler.fit_transform(df_scaled[numeric_cols])

    print("\n" + "=" * 70)
    print("📊 模块4：数据标准化完成")
    print("=" * 70)
    print(f"标准化指标数：{len(numeric_cols)}个")
    # 示例：打印核心指标标准化前后对比
    sample_ind = "跨境数据传输总量_TB"
    if sample_ind in numeric_cols:
        print(f"示例指标（{sample_ind}）：")
        print(f"  标准化前：均值={df[sample_ind].mean():.2f}, 标准差={df[sample_ind].std():.2f}")
        print(f"  标准化后：均值={df_scaled[sample_ind].mean():.4f}, 标准差={df_scaled[sample_ind].std():.4f}")
    print("=" * 70)
    return df_scaled, scaler, numeric_cols


# --------------------------
# 模块5：时间趋势分析（2019-2023）
# --------------------------
def analyze_time_trends(df, save_dir):
    """分析核心指标时间趋势，保存结果与图表"""
    # 核心分析指标
    key_indicators = [
        '跨境数据传输总量_TB',
        'GDP_亿元',
        '数字经济核心产业增加值_亿元',
        '总数据流出量_TB'
    ]

    # 过滤数据中存在的指标
    valid_indicators = [ind for ind in key_indicators if ind in df.columns]
    time_trend = df.groupby('年份')[valid_indicators].mean().reset_index()

    # 计算年增长率
    for ind in valid_indicators:
        if ind in ['跨境数据传输总量_TB', 'GDP_亿元']:
            time_trend[f'{ind}_增长率(%)'] = time_trend[ind].pct_change() * 100

    # 保存时间趋势表
    trend_save_path = os.path.join(save_dir["intermediate"], "time_trend_2019_2023.csv")
    time_trend.round(2).to_csv(trend_save_path, index=False, encoding='utf-8-sig')

    # 绘制趋势图
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    for idx, indicator in enumerate(valid_indicators):
        if idx < len(axes):
            ax = axes[idx]
            ax.plot(
                time_trend['年份'],
                time_trend[indicator],
                'o-', linewidth=3, markersize=8, color='steelblue',
                markerfacecolor='orange', markeredgecolor='darkblue'
            )
            ax.set_title(f'{indicator} 时间趋势（2019-2023）', fontsize=12, fontweight='bold')
            ax.set_xlabel('年份', fontsize=10)
            ax.set_ylabel(indicator, fontsize=10)
            ax.grid(True, alpha=0.3, linestyle='--')
            # 添加数值标签
            for x, y in zip(time_trend['年份'], time_trend[indicator]):
                ax.text(x, y + y * 0.01, f'{y:.0f}', ha='center', va='bottom', fontsize=9)

    # 保存趋势图
    fig_save_path = os.path.join(save_dir["figures"], "time_trend_analysis.png")
    plt.suptitle('粤港澳大湾区数据要素流动与经济发展时间趋势', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(fig_save_path, dpi=300, bbox_inches='tight')
    plt.close()

    # 打印结果
    print("\n" + "=" * 70)
    print("📈 模块5：时间趋势分析结果")
    print("=" * 70)
    print("核心指标年增长率（%）：")
    growth_cols = [col for col in time_trend.columns if '增长率' in col]
    print(time_trend[['年份'] + growth_cols].round(2).to_string(index=False))
    print(f"\n✅ 时间趋势表保存至：{trend_save_path}")
    print(f"✅ 时间趋势图保存至：{fig_save_path}")
    print("=" * 70)
    return time_trend


# --------------------------
# 模块6：空间分布分析（修复参数顺序：save_dir在前）
# --------------------------
def analyze_spatial_distribution(df, save_dir, target_year=2023):
    """分析目标年份空间分布，计算基尼系数，保存结果与图表"""
    # 筛选目标年份数据
    df_year = df[df['年份'] == target_year].copy()
    if len(df_year) == 0:
        raise ValueError(f"❌ 无{target_year}年数据，数据中包含年份：{sorted(df['年份'].unique())}")

    # 核心空间指标
    spatial_indicators = [
        '跨境数据传输总量_TB',
        'GDP_亿元',
        '5G基站数量',
        '总数据流出量_TB'
    ]
    valid_indicators = [ind for ind in spatial_indicators if ind in df_year.columns]

    # 基尼系数计算函数
    def gini_coefficient(x):
        x = np.sort(x.dropna())
        n = len(x)
        if n == 0 or x.sum() == 0:
            return 0.0
        cumx = np.cumsum(x)
        return (n + 1 - 2 * np.sum(cumx) / cumx[-1]) / n

    # 保存空间分布原始数据
    spatial_save_path = os.path.join(save_dir["intermediate"], f"spatial_distribution_{target_year}.csv")
    df_year[['城市'] + valid_indicators].sort_values(valid_indicators[0], ascending=False).to_csv(
        spatial_save_path, index=False, encoding='utf-8-sig'
    )

    # 绘制空间分布水平条形图
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    axes = axes.flatten()

    for idx, indicator in enumerate(valid_indicators):
        if idx < len(axes):
            ax = axes[idx]
            # 按指标值升序排序
            df_sorted = df_year.sort_values(indicator, ascending=True)
            bars = ax.barh(
                df_sorted['城市'],
                df_sorted[indicator],
                color='cornflowerblue', alpha=0.8, edgecolor='navy', linewidth=0.5
            )
            # 计算基尼系数
            gini = gini_coefficient(df_sorted[indicator])
            # 图表美化
            ax.set_title(
                f'{target_year}年 {indicator}\n（基尼系数：{gini:.3f}）',
                fontsize=11, fontweight='bold'
            )
            ax.set_xlabel(indicator, fontsize=10)
            ax.grid(True, alpha=0.3, linestyle='--', axis='x')
            # 添加数值标签
            for bar in bars:
                width = bar.get_width()
                ax.text(width + width * 0.01, bar.get_y() + bar.get_height() / 2, f'{width:.0f}',
                        ha='left', va='center', fontsize=9)

    # 保存空间分布图
    fig_save_path = os.path.join(save_dir["figures"], f"spatial_distribution_{target_year}.png")
    plt.suptitle(f'{target_year}年粤港澳大湾区核心指标空间分布', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(fig_save_path, dpi=300, bbox_inches='tight')
    plt.close()

    # 保存基尼系数结果
    gini_result = pd.DataFrame({
        '指标名称': valid_indicators,
        '基尼系数': [gini_coefficient(df_year[ind]) for ind in valid_indicators],
        '不平等程度': [
            "完全平等" if gini < 0.2 else "轻度不平等" if gini < 0.3 else
            "中度不平等" if gini < 0.5 else "高度不平等"
            for gini in [gini_coefficient(df_year[ind]) for ind in valid_indicators]
        ]
    })
    gini_save_path = os.path.join(save_dir["intermediate"], f"gini_coefficient_{target_year}.csv")
    gini_result.round(3).to_csv(gini_save_path, index=False, encoding='utf-8-sig')

    # 打印结果
    print("\n" + "=" * 70)
    print(f"🌍 模块6：{target_year}年空间分布分析结果")
    print("=" * 70)
    print(f"空间不平等度量（基尼系数）：")
    print(gini_result.round(3).to_string(index=False))
    print(f"\n✅ 空间分布数据保存至：{spatial_save_path}")
    print(f"✅ 基尼系数结果保存至：{gini_save_path}")
    print(f"✅ 空间分布图保存至：{fig_save_path}")
    print("=" * 70)
    return df_year


# --------------------------
# 模块7：相关性分析（修复参数顺序：save_dir在前）
# --------------------------
def analyze_correlation(df, save_dir, target_year=2023):
    """分析核心指标相关性，保存相关矩阵与强相关对"""
    # 筛选目标年份数据
    df_year = df[df['年份'] == target_year].copy()
    if len(df_year) == 0:
        raise ValueError(f"❌ 无{target_year}年数据，数据中包含年份：{sorted(df['年份'].unique())}")

    # 核心相关性指标（用政务API替代不存在的"API调用量_亿次"）
    corr_indicators = [
        '跨境数据传输总量_TB',
        '总数据流出量_TB',
        '政务API调用量_亿次',
        'GDP_亿元',
        '数字经济核心产业增加值_亿元',
        '研发经费投入_亿元',
        '5G基站数量'
    ]

    # 过滤数据中存在的指标
    existing_cols = df_year.columns.tolist()
    valid_indicators = [ind for ind in corr_indicators if ind in existing_cols]
    missing_indicators = list(set(corr_indicators) - set(valid_indicators))

    # 打印指标筛选结果
    print("\n" + "=" * 70)
    print(f"🔗 模块7：{target_year}年相关性分析")
    print("=" * 70)
    if missing_indicators:
        print(f"⚠️  缺失以下指标，已自动排除：{missing_indicators}")
    print(f"✅ 实际参与分析的指标（{len(valid_indicators)}个）：")
    for i, ind in enumerate(valid_indicators, 1):
        print(f"   {i:2d}. {ind}")

    # 计算Pearson相关系数矩阵
    df_corr = df_year[valid_indicators].dropna()
    if len(df_corr) < 3:
        raise ValueError(f"❌ 有效样本数过少（仅{len(df_corr)}个城市），无法计算相关性")
    corr_matrix = df_corr.corr(method='pearson')

    # 保存相关矩阵
    corr_matrix_save_path = os.path.join(save_dir["intermediate"], f"correlation_matrix_{target_year}.csv")
    corr_matrix.round(3).to_csv(corr_matrix_save_path, encoding='utf-8-sig')

    # 绘制相关性热力图（上三角掩码）
    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))  # 上三角掩码
    im = ax.imshow(corr_matrix.values, cmap='RdBu_r', vmin=-1, vmax=1)  # 红蓝配色

    # 添加数值标签（强相关用白色粗体）
    for i in range(len(corr_matrix.columns)):
        for j in range(len(corr_matrix.columns)):
            if not mask[i, j]:  # 仅显示下三角
                corr_val = corr_matrix.iloc[i, j]
                text_color = 'white' if abs(corr_val) >= 0.7 else 'black'
                text_weight = 'bold' if abs(corr_val) >= 0.7 else 'normal'
                ax.text(
                    j, i, f'{corr_val:.2f}',
                    ha='center', va='center', color=text_color,
                    fontsize=10, fontweight=text_weight
                )

    # 简化坐标轴标签
    def simplify_label(label):
        suffixes = ['_TB', '_亿元', '_亿次', '_个']
        for suffix in suffixes:
            if label.endswith(suffix):
                return label.replace(suffix, '')
        return label

    simplified_labels = [simplify_label(ind) for ind in corr_matrix.columns]
    ax.set_xticks(range(len(corr_matrix.columns)))
    ax.set_yticks(range(len(corr_matrix.columns)))
    ax.set_xticklabels(simplified_labels, rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(simplified_labels, fontsize=10)

    # 添加颜色条与标题
    cbar = plt.colorbar(im, ax=ax, label='Pearson相关系数（-1=完全负相关，1=完全正相关）')
    ax.set_title(
        f'{target_year}年核心指标相关性矩阵（有效样本：{len(df_corr)}个城市）',
        fontsize=14, fontweight='bold', pad=20
    )

    # 保存热力图
    fig_save_path = os.path.join(save_dir["figures"], f"correlation_matrix_{target_year}.png")
    plt.tight_layout()
    plt.savefig(fig_save_path, dpi=300, bbox_inches='tight')
    plt.close()

    # 筛选强相关对（|r|>0.7）
    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) > 0.7:
                high_corr_pairs.append({
                    '变量1': corr_matrix.columns[i],
                    '变量2': corr_matrix.columns[j],
                    '相关系数': round(corr_val, 3),
                    '相关性类型': '强正相关' if corr_val > 0 else '强负相关'
                })

    # 按相关系数绝对值排序
    high_corr_pairs.sort(key=lambda x: abs(x['相关系数']), reverse=True)

    # 保存强相关对
    if high_corr_pairs:
        high_corr_save_path = os.path.join(save_dir["intermediate"], f"high_correlation_pairs_{target_year}.csv")
        pd.DataFrame(high_corr_pairs).to_csv(high_corr_save_path, index=False, encoding='utf-8-sig')
        print(f"\n🔥 {target_year}年强相关变量对（|r|>0.7）：")
        for idx, pair in enumerate(high_corr_pairs, 1):
            print(f"   {idx}. {pair['变量1']:18s} ↔ {pair['变量2']:18s} | {pair['相关性类型']}（r={pair['相关系数']}）")
        print(f"\n✅ 强相关对保存至：{high_corr_save_path}")
    else:
        print(f"\n⚠️  未发现强相关变量对，可尝试降低阈值（如0.6）")

    # 打印保存日志
    print(f"\n✅ 相关性矩阵保存至：{corr_matrix_save_path}")
    print(f"✅ 相关性热力图保存至：{fig_save_path}")
    print("=" * 70)
    return corr_matrix, high_corr_pairs


# --------------------------
# 模块8：保存处理后数据（清洁数据+标准化数据）
# --------------------------
def save_processed_data(df_raw, df_processed, scaler, numeric_cols, save_dir):
    """保存预处理后的数据及标准化参数"""
    print("\n" + "=" * 70)
    print("💾 模块8：处理后数据保存")
    print("=" * 70)

    # 1. 保存原始尺度清洁数据（缺失值+异常值处理后）
    raw_save_path = os.path.join(save_dir["clean_data"], "clean_data_raw_scale.csv")
    df_raw.to_csv(raw_save_path, index=False, encoding='utf-8-sig')

    # 2. 保存标准化后数据（建模用）
    scaled_save_path = os.path.join(save_dir["clean_data"], "clean_data_scaled.csv")
    df_processed.to_csv(scaled_save_path, index=False, encoding='utf-8-sig')

    # 3. 保存标准化器参数（用于逆变换）
    if scaler and numeric_cols:
        scaler_params = pd.DataFrame({
            '指标名称': numeric_cols,
            '均值': scaler.mean_,
            '标准差': scaler.scale_
        })
        scaler_save_path = os.path.join(save_dir["clean_data"], "scaler_parameters.csv")
        scaler_params.round(4).to_csv(scaler_save_path, index=False, encoding='utf-8-sig')
        print(f"✅ 标准化器参数保存至：{scaler_save_path}")

    # 4. 保存数据说明文档
    readme_content = f"""# 粤港澳大湾区数据要素流动预处理结果说明
## 数据来源
- 主数据：main_data_advanced.csv
- OD矩阵数据：od_matrix.csv
- 处理时间：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

## 包含文件
1. clean_data_raw_scale.csv：原始尺度清洁数据
   - 处理步骤：数据整合→缺失值处理（多重插补）→异常值处理（Winsorize缩尾）
   - 用途：时间趋势、空间分布分析（保留原始单位，如TB、亿元）

2. clean_data_scaled.csv：Z-score标准化数据
   - 处理步骤：基于原始清洁数据进行Z-score标准化（均值≈0，标准差≈1）
   - 用途：后续建模（PCA、聚类、回归等），消除量纲影响

3. scaler_parameters.csv：标准化参数
   - 包含指标：每个数值型指标的均值+标准差
   - 逆变换公式：原始值 = 标准化值 × 标准差 + 均值

## 数据概况
- 样本数量：{df_raw.shape[0]}条（11城市×{df_raw['年份'].nunique()}年）
- 指标数量：{df_raw.shape[1]}个（含数据流动、经济、创新、基础设施维度）
- 覆盖城市：{', '.join(df_raw['城市'].unique())}
- 时间跨度：{df_raw['年份'].min()}-{df_raw['年份'].max()}年
"""
    readme_save_path = os.path.join(save_dir["clean_data"], "README.md")
    with open(readme_save_path, 'w', encoding='utf-8') as f:
        f.write(readme_content)

    # 打印保存日志
    print(f"✅ 原始尺度清洁数据保存至：{raw_save_path}")
    print(f"✅ 标准化后数据保存至：{scaled_save_path}")
    print(f"✅ 数据说明文档保存至：{readme_save_path}")
    print(f"\n📊 数据概况：")
    print(f"  - 清洁数据形状：{df_raw.shape}（样本数×指标数）")
    print(f"  - 标准化指标数：{len(numeric_cols) if numeric_cols else 0}个")
    print(f"  - 覆盖城市数：{df_raw['城市'].nunique()}个")
    print("=" * 70)


# --------------------------
# 主函数：统一调用所有模块
# --------------------------
def run_experiment1(
        main_data_path="main_data_advanced.csv",
        od_data_path="od_matrix.csv",
        save_root="processed_data"
):
    print("=" * 70)
    print("🚀 实验1：粤港澳大湾区数据要素流动分析启动")
    print("=" * 70)

    # 步骤1：创建保存目录
    save_dirs = create_save_dir(save_root)

    # 步骤2：数据加载与整合
    main_df = load_main_data(main_data_path)
    od_df = load_od_data(od_data_path)
    df_integrated = integrate_data(main_df, od_df)

    # 步骤3：数据预处理（缺失值→异常值→标准化）
    df_missing_handled = handle_missing_values(df_integrated)
    df_clean_raw = detect_and_handle_outliers(df_missing_handled)  # 原始尺度清洁数据
    df_scaled, scaler, numeric_cols = normalize_data(df_clean_raw)  # 标准化数据

    # 步骤4：探索性分析（时间→空间→相关性）
    time_trend = analyze_time_trends(df_clean_raw, save_dirs)
    spatial_result = analyze_spatial_distribution(df_clean_raw, save_dirs, target_year=2023)  # 修复参数顺序
    corr_matrix, high_corr_pairs = analyze_correlation(df_clean_raw, save_dirs, target_year=2023)  # 修复参数顺序

    # 步骤5：保存所有处理结果
    save_processed_data(
        df_raw=df_clean_raw,
        df_processed=df_scaled,
        scaler=scaler,
        numeric_cols=numeric_cols,
        save_dir=save_dirs
    )

    # 生成结果汇总字典
    final_result = {
        "raw_clean_data": df_clean_raw,  # 原始尺度清洁数据
        "scaled_data": df_scaled,  # 标准化数据
        "time_trend": time_trend,  # 时间趋势结果
        "spatial_distribution": spatial_result,  # 空间分布结果
        "correlation_matrix": corr_matrix,  # 相关性矩阵
        "high_corr_pairs": high_corr_pairs,  # 强相关对
        "save_dirs": save_dirs,  # 保存目录路径
        "scaler_params": pd.DataFrame({  # 标准化参数
            '指标名称': numeric_cols,
            '均值': scaler.mean_ if scaler else [],
            '标准差': scaler.scale_ if scaler else []
        })
    }

    # 最终提示
    print("\n" + "=" * 70)
    print("🎉 实验1：所有模块执行完成！")
    print("=" * 70)
    print("📁 生成文件清单（根目录：{save_root}）：")
    print("  1. clean_data/：预处理后核心数据")
    print("     - clean_data_raw_scale.csv（原始尺度清洁数据）")
    print("     - clean_data_scaled.csv（标准化数据）")
    print("     - scaler_parameters.csv（标准化参数）")
    print("     - README.md（数据说明）")
    print("  2. intermediate/：中间分析结果")
    print("     - time_trend_2019_2023.csv（时间趋势表）")
    print("     - spatial_distribution_2023.csv（空间分布数据）")
    print("     - gini_coefficient_2023.csv（基尼系数）")
    print("     - correlation_matrix_2023.csv（相关性矩阵）")
    print("     - high_correlation_pairs_2023.csv（强相关对）")
    print("  3. figures/：可视化图片（300dpi）")
    print("     - time_trend_analysis.png（时间趋势图）")
    print("     - spatial_distribution_2023.png（空间分布图）")
    print("     - correlation_matrix_2023.png（相关性热力图）")
    print("=" * 70)

    return final_result


# --------------------------
# 执行实验（修改路径后运行）
# --------------------------
if __name__ == "__main__":
    # 配置文件路径（根据实际位置修改）
    MAIN_DATA_PATH = "main_data_advanced.csv"  # 主数据路径
    OD_DATA_PATH = "od_matrix.csv"  # OD矩阵路径
    SAVE_ROOT = "processed_data"  # 结果保存根目录

    # 执行实验
    experiment_result = run_experiment1(
        main_data_path=MAIN_DATA_PATH,
        od_data_path=OD_DATA_PATH,
        save_root=SAVE_ROOT
    )

    # 打印保存目录绝对路径（便于查找结果）
    print(f"\n 结果保存目录（绝对路径）：")
    for dir_name, dir_path in experiment_result["save_dirs"].items():
        print(f"  - {dir_name}: {os.path.abspath(dir_path)}")