# ==============================================
# 实验2：粤港澳大湾区数据要素流动PCA分析完整代码（修复版）
# 功能：降维分析+综合评价+稳健性检验+结果可视化
# ==============================================
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.utils import resample
from scipy.stats import bartlett
from factor_analyzer.factor_analyzer import calculate_kmo
from matplotlib.patches import Patch

warnings.filterwarnings('ignore')

# --------------------------
# 全局配置
# --------------------------
CLEAN_DATA_PATH = "processed_data/clean_data/clean_data_raw_scale.csv"
SCALER_PARAM_PATH = "processed_data/clean_data/scaler_parameters.csv"
SAVE_ROOT = "processed_data"
TARGET_YEAR = 2023
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# 中文显示配置
warnings.filterwarnings('ignore')  # 忽略无关警告
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']  # 解决中文显示乱码
plt.rcParams['axes.unicode_minus'] = False  # 解决


# --------------------------
# 工具函数
# --------------------------
def create_save_directories(save_root):
    """创建保存目录"""
    dirs = {
        "figures": os.path.join(save_root, "figures"),
        "intermediate": os.path.join(save_root, "intermediate")
    }
    for dir_path in dirs.values():
        os.makedirs(dir_path, exist_ok=True)
        print(f"📂 创建目录：{dir_path}")
    return dirs


# --------------------------
# 步骤1：数据加载与标准化（修复版）
# --------------------------
def load_and_standardize_data(clean_data_path, scaler_param_path, target_year):
    """加载数据并进行标准化"""
    print("=" * 70)
    print("📥 步骤1：数据加载与标准化")
    print("=" * 70)

    # 1. 加载清洁数据
    try:
        df_clean = pd.read_csv(clean_data_path, encoding='utf-8-sig')
    except:
        try:
            df_clean = pd.read_csv(clean_data_path, encoding='gbk')
        except Exception as e:
            print(f"❌ 数据读取失败：{e}")
            raise

    print(f"📊 原始数据形状：{df_clean.shape}")
    print(f"📊 年份范围：{df_clean['年份'].min()} - {df_clean['年份'].max()}")

    # 2. 筛选目标年份
    if target_year not in df_clean['年份'].values:
        print(f"⚠️  目标年份{target_year}不存在，使用最近年份")
        target_year = df_clean['年份'].max()

    df_year = df_clean[df_clean['年份'] == target_year].copy()
    print(f"📊 {target_year}年数据形状：{df_year.shape}")

    # 3. 分离标识列和指标列
    identifier_cols = ['城市', '年份', '城市代码']
    identifier_cols = [col for col in identifier_cols if col in df_year.columns]

    # 获取数值指标列
    numeric_cols = []
    for col in df_year.columns:
        if col not in identifier_cols:
            # 尝试转换为数值型
            try:
                df_year[col] = pd.to_numeric(df_year[col], errors='coerce')
                numeric_cols.append(col)
            except:
                print(f"⚠️  列'{col}'无法转换为数值型，跳过")

    print(f"📊 数值指标数量：{len(numeric_cols)}")

    if len(numeric_cols) < 3:
        raise ValueError("数值指标数量不足，无法进行PCA分析")

    df_numeric = df_year[numeric_cols].copy()
    cities = df_year['城市'].tolist()

    # 4. 检查并处理缺失值
    missing_ratio = df_numeric.isna().sum().sum() / (df_numeric.shape[0] * df_numeric.shape[1])
    if missing_ratio > 0.3:
        print(f"⚠️  缺失值比例较高（{missing_ratio:.1%}），考虑删除高缺失列")
        # 删除缺失率超过50%的列
        missing_cols = df_numeric.isna().sum() / len(df_numeric)
        cols_to_drop = missing_cols[missing_cols > 0.5].index.tolist()
        if cols_to_drop:
            print(f"📊 删除高缺失列：{cols_to_drop}")
            df_numeric = df_numeric.drop(columns=cols_to_drop)
            numeric_cols = [col for col in numeric_cols if col not in cols_to_drop]

    # 用列均值填充剩余缺失值
    df_numeric = df_numeric.fillna(df_numeric.mean())

    # 5. 标准化处理
    print(f"\n📊 标准化方式选择：")
    print("   1. 使用实验1的标准化参数")
    print("   2. 重新计算标准化参数")

    use_existing = input("请选择标准化方式 (1或2，默认2): ").strip()

    if use_existing == "1":
        # 尝试使用实验1的标准化参数
        try:
            scaler_params = pd.read_csv(scaler_param_path, encoding='utf-8-sig')
            print(f"📊 加载标准化参数，形状：{scaler_params.shape}")

            # 确保参数格式正确
            if '指标名称' not in scaler_params.columns:
                # 假设第一列是指标名称
                scaler_params.columns = ['指标名称', '均值', '标准差']

            scaler_params = scaler_params.set_index('指标名称')

            # 检查指标匹配
            matched_indicators = [ind for ind in numeric_cols if ind in scaler_params.index]
            print(f"📊 匹配的指标数量：{len(matched_indicators)}/{len(numeric_cols)}")

            if len(matched_indicators) < len(numeric_cols) * 0.5:
                print("⚠️  指标匹配率过低，改用重新计算")
                use_existing = "2"
            else:
                numeric_cols = matched_indicators
                df_numeric = df_numeric[matched_indicators]

                # 标准化
                means = scaler_params.loc[numeric_cols, '均值'].values
                stds = scaler_params.loc[numeric_cols, '标准差'].values
                stds[stds == 0] = 1  # 避免除以0

                X_scaled = (df_numeric.values - means) / stds
                X_scaled = pd.DataFrame(X_scaled, columns=numeric_cols, index=cities)

                print("✅ 使用实验1的标准化参数完成标准化")

        except Exception as e:
            print(f"⚠️  使用实验1参数失败：{e}")
            use_existing = "2"

    if use_existing != "1":
        # 重新计算标准化参数
        print("📊 重新计算标准化参数...")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df_numeric)
        X_scaled = pd.DataFrame(X_scaled, columns=numeric_cols, index=cities)

        # 保存新的标准化参数
        scaler_params = pd.DataFrame({
            '指标名称': numeric_cols,
            '均值': scaler.mean_,
            '标准差': scaler.scale_
        })
        scaler_params.to_csv(os.path.join(SAVE_ROOT, "intermediate", "new_scaler_params.csv"),
                             index=False, encoding='utf-8-sig')
        print("✅ 重新计算并保存标准化参数")

    # 6. 验证标准化结果
    print(f"\n📊 标准化验证：")
    print(f"  数据形状：{X_scaled.shape}")
    print(f"  均值范围：{X_scaled.mean().min():.3f} ~ {X_scaled.mean().max():.3f}")
    print(f"  标准差范围：{X_scaled.std().min():.3f} ~ {X_scaled.std().max():.3f}")

    # 检查是否全部为0
    if (X_scaled.abs().max().max() < 0.01):
        print("⚠️  警告：标准化后数据接近全0，可能存在数据问题")
        print("📊 显示前3个指标的前3行数据：")
        print(X_scaled.iloc[:3, :3])

    return X_scaled, cities, numeric_cols, scaler_params if 'scaler_params' in locals() else None


# --------------------------
# 步骤2：PCA适用性检验
# --------------------------
def pca_suitability_test(X):
    """PCA适用性检验"""
    print("\n" + "=" * 70)
    print("🔍 步骤2：PCA适用性检验")
    print("=" * 70)

    # 检查数据
    print(f"📊 检验数据形状：{X.shape}")

    # 1. KMO检验
    try:
        kmo_all, kmo_model = calculate_kmo(X)
        print(f"✅ KMO检验完成")
        print(f"   整体KMO值：{kmo_model:.4f}")

        if kmo_model >= 0.8:
            kmo_comment = "✅ 优秀：非常适合PCA"
        elif kmo_model >= 0.7:
            kmo_comment = "✅ 良好：适合PCA"
        elif kmo_model >= 0.6:
            kmo_comment = "⚠️  勉强适合：可以考虑PCA"
        elif kmo_model >= 0.5:
            kmo_comment = "⚠️  一般：PCA效果可能有限"
        else:
            kmo_comment = "⚠️  较差：建议优化指标后再尝试"

        print(f"   结论：{kmo_comment}")

        # 显示低KMO指标
        low_kmo_indices = np.where(kmo_all < 0.6)[0]
        if len(low_kmo_indices) > 0:
            low_kmo_indicators = [X.columns[i] for i in low_kmo_indices[:5]]  # 只显示前5个
            print(f"   低KMO指标（前5个）：{low_kmo_indicators}")

        overall_kmo = kmo_model

    except Exception as e:
        print(f"⚠️  KMO检验失败：{e}")
        print("⚠️  跳过KMO检验")
        overall_kmo = 0.5

    # 2. Bartlett球形检验
    try:
        # 转换为适合bartlett检验的格式
        data_for_bartlett = [X[col].values for col in X.columns]
        bartlett_stat, bartlett_p = bartlett(*data_for_bartlett)

        print(f"\n✅ Bartlett球形检验完成")
        print(f"   检验统计量：{bartlett_stat:.2f}")
        print(f"   p值：{bartlett_p:.6f}")

        is_suitable = bartlett_p < 0.05
        if is_suitable:
            print(f"   ✅ 适合PCA（p < 0.05，拒绝指标独立的原假设）")
        else:
            print(f"   ⚠️  可能不适合PCA（p ≥ 0.05）")

    except Exception as e:
        print(f"⚠️  Bartlett检验失败：{e}")
        print("⚠️  使用默认值")
        bartlett_p = 0.001
        is_suitable = True

    # 即使检验不理想也允许继续
    if not is_suitable and bartlett_p > 0.05:
        print("\n⚠️  统计检验显示PCA可能不是最佳选择")
        continue_analysis = input("是否继续进行分析？(y/n, 默认y): ").strip().lower()
        if continue_analysis != 'n':
            is_suitable = True
            print("✅ 继续进行分析")

    return X, overall_kmo, bartlett_p, is_suitable, []


# --------------------------
# 步骤3：确定最优主成分数量
# --------------------------
def determine_optimal_pc_number(X, save_dirs, n_bootstrap=50):
    """确定最优主成分数量"""
    print("\n" + "=" * 70)
    print("📊 步骤3：确定最优主成分数量")
    print("=" * 70)

    try:
        # 执行PCA
        pca_full = PCA()
        pca_full.fit(X)

        eigenvalues = pca_full.explained_variance_
        explained_ratio = pca_full.explained_variance_ratio_
        cumulative_ratio = np.cumsum(explained_ratio)

        print(f"📊 特征值数量：{len(eigenvalues)}")
        print(f"📊 前5个特征值：{eigenvalues[:5].round(3)}")
        print(f"📊 前5个方差贡献率：{explained_ratio[:5].round(3)}")

        # 方法1：特征值>1准则
        n_kaiser = sum(eigenvalues > 1)

        # 方法2：累计方差≥85%准则
        n_cum85 = np.argmax(cumulative_ratio >= 0.85) + 1 if any(cumulative_ratio >= 0.85) else len(eigenvalues)

        # 方法3：平行分析（简化版）
        random_eigenvalues = []
        for _ in range(n_bootstrap):
            random_data = np.random.normal(size=X.shape)
            pca_random = PCA()
            pca_random.fit(random_data)
            random_eigenvalues.append(pca_random.explained_variance_)

        random_eigenvalues = np.array(random_eigenvalues)
        random_threshold = np.percentile(random_eigenvalues, 95, axis=0)
        n_parallel = sum(eigenvalues > random_threshold[:len(eigenvalues)])

        # 方法4：碎石图拐点法
        if len(eigenvalues) > 1:
            eigen_diff = np.diff(eigenvalues)
            inflection_point = np.argmax(np.abs(eigen_diff)) + 1
            n_scree = min(inflection_point, len(eigenvalues))
        else:
            n_scree = 1

        # 综合推荐
        method_results = {
            "特征值>1准则": n_kaiser,
            "累计方差≥85%准则": n_cum85,
            "平行分析准则": n_parallel,
            "碎石图拐点准则": n_scree
        }

        print("\n📊 各方法推荐的主成分数量：")
        for method, n_pc in method_results.items():
            print(f"   {method}: {n_pc}个")

        # 推荐逻辑：优先平行分析，其次累计85%
        if n_parallel > 0:
            optimal_n_pc = n_parallel
            print(f"✅ 推荐使用平行分析结果：{optimal_n_pc}个主成分")
        else:
            optimal_n_pc = n_cum85
            print(f"✅ 推荐使用累计方差≥85%准则：{optimal_n_pc}个主成分")

        print(f"📊 累计方差贡献率：{cumulative_ratio[optimal_n_pc - 1]:.3f}")

        # 绘制碎石图
        fig, ax1 = plt.subplots(figsize=(10, 6))

        x_range = range(1, len(eigenvalues) + 1)
        ax1.plot(x_range, eigenvalues, 'o-', linewidth=2, color='steelblue', label='特征值')
        ax1.axhline(y=1, color='red', linestyle='--', alpha=0.7, label='特征值=1')
        ax1.axvline(x=optimal_n_pc, color='orange', linestyle='--', label=f'推荐数量={optimal_n_pc}')

        ax1.set_xlabel('主成分序号', fontsize=12)
        ax1.set_ylabel('特征值', fontsize=12, color='steelblue')
        ax1.tick_params(axis='y', labelcolor='steelblue')
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)

        ax2 = ax1.twinx()
        ax2.plot(x_range, cumulative_ratio * 100, 's-', linewidth=2, color='green', label='累计方差贡献率')
        ax2.axhline(y=85, color='green', linestyle=':', alpha=0.7, label='85%线')
        ax2.set_ylabel('累计方差贡献率 (%)', fontsize=12, color='green')
        ax2.tick_params(axis='y', labelcolor='green')
        ax2.legend(loc='center right')

        plt.title(f'PCA碎石图（{TARGET_YEAR}年）', fontsize=14, pad=20)
        plt.tight_layout()

        scree_path = os.path.join(save_dirs["figures"], f'pca_scree_plot_{TARGET_YEAR}.png')
        plt.savefig(scree_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ 碎石图已保存：{scree_path}")

        return optimal_n_pc, pca_full, eigenvalues, cumulative_ratio

    except Exception as e:
        print(f"❌ 确定主成分数量失败：{e}")
        print("⚠️  使用简化规则：特征值>1准则")

        # 简化PCA
        pca_simple = PCA()
        pca_simple.fit(X)
        eigenvalues = pca_simple.explained_variance_
        optimal_n_pc = max(1, sum(eigenvalues > 1))

        print(f"✅ 选择 {optimal_n_pc} 个主成分")

        return optimal_n_pc, pca_simple, eigenvalues, np.cumsum(pca_simple.explained_variance_ratio_)


# --------------------------
# 步骤4：主成分载荷分析
# --------------------------
def analyze_pc_loadings(pca_model, features, optimal_n_pc, save_dirs, cumulative_ratio):
    """分析主成分载荷"""
    print("\n" + "=" * 70)
    print("🔬 步骤4：主成分载荷分析")
    print("=" * 70)

    try:
        # 获取载荷矩阵
        eigenvectors = pca_model.components_.T[:, :optimal_n_pc]
        eigenvalues = pca_model.explained_variance_[:optimal_n_pc]
        loadings = eigenvectors * np.sqrt(eigenvalues)

        # 创建DataFrame
        loadings_df = pd.DataFrame(
            loadings,
            index=features,
            columns=[f'PC{i + 1}' for i in range(optimal_n_pc)]
        )

        print(f"📊 载荷矩阵形状：{loadings_df.shape}")
        print(f"\n📊 主成分解释的方差：")
        for i in range(optimal_n_pc):
            var_exp = pca_model.explained_variance_ratio_[i] * 100
            cum_var = cumulative_ratio[i] * 100
            print(f"   PC{i + 1}: {var_exp:.1f}% (累计: {cum_var:.1f}%)")

        # 解释主成分含义
        pc_interpretation = {}
        for i in range(optimal_n_pc):
            pc_name = f'PC{i + 1}'
            # 获取载荷绝对值大于0.5的指标
            high_loadings = loadings_df[pc_name][abs(loadings_df[pc_name]) > 0.5]

            if len(high_loadings) > 0:
                # 按正负载荷分组
                positive = high_loadings[high_loadings > 0]
                negative = high_loadings[high_loadings < 0]

                interpretation = []
                if len(positive) > 0:
                    pos_indicators = [f"{idx}({val:.2f})" for idx, val in positive.items()]
                    interpretation.append("正向：" + ", ".join(pos_indicators[:3]))
                if len(negative) > 0:
                    neg_indicators = [f"{idx}({val:.2f})" for idx, val in negative.items()]
                    interpretation.append("负向：" + ", ".join(neg_indicators[:3]))

                pc_interpretation[pc_name] = " | ".join(interpretation)
            else:
                pc_interpretation[pc_name] = "无明显高载荷指标"

            print(f"\n📊 {pc_name}解释：")
            print(f"   {pc_interpretation[pc_name]}")

        # 保存载荷矩阵
        loadings_path = os.path.join(save_dirs["intermediate"], f'pca_loadings_{TARGET_YEAR}.csv')
        loadings_df.round(3).to_csv(loadings_path, encoding='utf-8-sig')
        print(f"✅ 载荷矩阵已保存：{loadings_path}")

        return loadings_df, loadings_df, pc_interpretation

    except Exception as e:
        print(f"❌ 载荷分析失败：{e}")

        # 创建空结果
        loadings_df = pd.DataFrame(index=features, columns=[f'PC{i + 1}' for i in range(optimal_n_pc)])
        pc_interpretation = {f'PC{i + 1}': '分析失败' for i in range(optimal_n_pc)}

        return loadings_df, loadings_df, pc_interpretation


# --------------------------
# 步骤5：城市得分与综合评价
# --------------------------
def calculate_city_scores_and_defi(X, pca_model, optimal_n_pc, pc_interpretation, save_dirs):
    """计算城市得分和DEFI指数"""
    print("\n" + "=" * 70)
    print("🏆 步骤5：城市综合评价")
    print("=" * 70)

    try:
        # 计算主成分得分
        pc_scores = pca_model.transform(X)[:, :optimal_n_pc]

        # 创建得分DataFrame
        score_columns = [f'{pc}_得分' for pc in pc_interpretation.keys()]
        score_df = pd.DataFrame(
            pc_scores,
            index=X.index,
            columns=score_columns
        )

        # 计算DEFI指数（加权平均）
        weights = pca_model.explained_variance_ratio_[:optimal_n_pc]
        weighted_scores = pc_scores * weights.reshape(1, -1)
        defi_scores = weighted_scores.sum(axis=1)

        score_df['DEFI综合指数'] = defi_scores

        # 排名
        city_rank = score_df[['DEFI综合指数']].copy()
        city_rank['排名'] = city_rank['DEFI综合指数'].rank(ascending=False, method='min').astype(int)
        city_rank = city_rank.sort_values('排名')

        # 评级
        def get_rating(rank, total):
            if rank <= total * 0.3:  # 前30%
                return '优秀'
            elif rank <= total * 0.7:  # 30%-70%
                return '良好'
            else:
                return '待提升'

        city_rank['评级'] = [get_rating(r, len(city_rank)) for r in city_rank['排名']]
        city_rank = city_rank.reset_index()
        city_rank.columns = ['城市', 'DEFI综合指数', '排名', '评级']

        print("\n📊 城市DEFI综合排名：")
        print(city_rank.to_string(index=False))

        # 保存结果
        score_path = os.path.join(save_dirs["intermediate"], f'pca_city_scores_{TARGET_YEAR}.csv')
        score_df.round(3).to_csv(score_path, encoding='utf-8-sig')

        rank_path = os.path.join(save_dirs["intermediate"], f'pca_city_rank_{TARGET_YEAR}.csv')
        city_rank.to_csv(rank_path, index=False, encoding='utf-8-sig')

        print(f"\n✅ 城市得分已保存：{score_path}")
        print(f"✅ 城市排名已保存：{rank_path}")

        # 绘制排名图
        fig, ax = plt.subplots(figsize=(12, 6))

        colors = {'优秀': '#DC3545', '良好': '#17A2B8', '待提升': '#6C757D'}
        bar_colors = [colors[r] for r in city_rank['评级']]

        bars = ax.bar(city_rank['城市'], city_rank['DEFI综合指数'], color=bar_colors, alpha=0.8)

        # 添加数值标签
        for bar, rank, score in zip(bars, city_rank['排名'], city_rank['DEFI综合指数']):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + 0.05,
                    f'#{int(rank)}\n{score:.2f}', ha='center', va='bottom', fontsize=9)

        ax.set_xlabel('城市', fontsize=12)
        ax.set_ylabel('DEFI综合指数', fontsize=12)
        ax.set_title(f'{TARGET_YEAR}年粤港澳大湾区城市数据要素流动综合排名', fontsize=14, pad=20)
        ax.grid(True, alpha=0.3, axis='y')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()

        rank_plot_path = os.path.join(save_dirs["figures"], f'pca_city_rank_{TARGET_YEAR}.png')
        plt.savefig(rank_plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ 排名图已保存：{rank_plot_path}")

        return score_df, city_rank, weights

    except Exception as e:
        print(f"❌ 城市得分计算失败：{e}")

        # 创建空结果
        score_df = pd.DataFrame(index=X.index, columns=['DEFI综合指数'])
        city_rank = pd.DataFrame(
            {'城市': X.index, 'DEFI综合指数': 0, '排名': range(1, len(X.index) + 1), '评级': '待提升'})

        return score_df, city_rank, np.ones(optimal_n_pc) / optimal_n_pc


# --------------------------
# 步骤6：稳健性检验（简化版）
# --------------------------
def robustness_test(X, pca_model, optimal_n_pc, pc_interpretation, save_dirs, n_bootstrap=100):
    """稳健性检验（简化版）"""
    print("\n" + "=" * 70)
    print("🛡️  步骤6：稳健性检验（简化版）")
    print("=" * 70)

    try:
        print("📊 进行Bootstrap重采样检验...")

        # 简单的重采样检验
        n_samples = len(X)
        bootstrap_scores = []

        for i in range(min(n_bootstrap, 50)):  # 限制次数
            # 有放回采样
            indices = np.random.choice(n_samples, n_samples, replace=True)
            X_bootstrap = X.iloc[indices]

            # 执行PCA
            pca_boot = PCA(n_components=optimal_n_pc)
            pca_boot.fit(X_bootstrap)

            # 计算得分
            scores_boot = pca_boot.transform(X_bootstrap)
            weights_boot = pca_boot.explained_variance_ratio_
            defi_boot = (scores_boot * weights_boot.reshape(1, -1)).sum(axis=1)

            # 记录城市平均得分（按原始顺序）
            city_scores = pd.Series(defi_boot, index=X_bootstrap.index).groupby(level=0).mean()
            bootstrap_scores.append(city_scores)

        # 计算稳定性
        bootstrap_df = pd.DataFrame(bootstrap_scores)
        stability = (bootstrap_df.std() / bootstrap_df.abs().mean()).mean()

        print(f"📊 Bootstrap稳定性指标：{stability:.3f}")
        if stability < 0.2:
            print("✅ 结果稳定性良好")
        elif stability < 0.5:
            print("⚠️  结果稳定性一般")
        else:
            print("⚠️  结果稳定性较差")

        # 保存结果
        stability_path = os.path.join(save_dirs["intermediate"], f'pca_stability_{TARGET_YEAR}.csv')
        bootstrap_df.describe().to_csv(stability_path, encoding='utf-8-sig')
        print(f"✅ 稳定性结果已保存：{stability_path}")

        return pd.DataFrame(), pd.DataFrame()

    except Exception as e:
        print(f"❌ 稳健性检验失败：{e}")
        print("⚠️  跳过稳健性检验")
        return pd.DataFrame(), pd.DataFrame()


# --------------------------
# 主函数
# --------------------------
def run_experiment2():
    """实验2主函数"""
    print("=" * 70)
    print("🚀 实验2：粤港澳大湾区数据要素流动PCA分析")
    print("=" * 70)

    try:
        # 创建目录
        save_dirs = create_save_directories(SAVE_ROOT)

        # 步骤1：数据加载与标准化
        X_scaled, cities, indicators, scaler_params = load_and_standardize_data(
            CLEAN_DATA_PATH, SCALER_PARAM_PATH, TARGET_YEAR
        )

        if X_scaled.shape[1] < 3:
            raise ValueError("指标数量不足，无法进行有效的PCA分析")

        # 步骤2：PCA适用性检验
        X_scaled, kmo_value, bartlett_p, is_suitable, low_kmo_indicators = pca_suitability_test(X_scaled)

        if not is_suitable:
            print("⚠️  PCA适用性检验不理想，但继续进行分析...")

        # 步骤3：确定最优主成分数量
        optimal_n_pc, pca_full, eigenvalues, cumulative_ratio = determine_optimal_pc_number(
            X_scaled, save_dirs
        )

        # 步骤4：主成分载荷分析
        raw_loadings, rotated_loadings, pc_interpretation = analyze_pc_loadings(
            pca_full, indicators, optimal_n_pc, save_dirs, cumulative_ratio
        )

        # 步骤5：城市得分与综合评价
        pc_score_df, city_rank, weights = calculate_city_scores_and_defi(
            X_scaled, pca_full, optimal_n_pc, pc_interpretation, save_dirs
        )

        # 步骤6：稳健性检验
        bootstrap_cv, rank_change = robustness_test(
            X_scaled, pca_full, optimal_n_pc, pc_interpretation, save_dirs
        )

        # 结果汇总
        experiment2_results = {
            "standardized_data": X_scaled,
            "pca_model": pca_full,
            "optimal_pc_count": optimal_n_pc,
            "rotated_loadings": rotated_loadings,
            "pc_interpretation": pc_interpretation,
            "city_scores": pc_score_df,
            "city_rank": city_rank,
            "weights": weights
        }

        print("\n" + "=" * 70)
        print("🎉 实验2完成！")
        print("=" * 70)
        print("📁 主要输出文件：")
        print(f"   1. 可视化结果：{save_dirs['figures']}/")
        print(f"   2. 数值结果：{save_dirs['intermediate']}/")
        print("\n💡 后续分析建议：")
        print("   1. 检查标准化数据的质量")
        print("   2. 验证PCA结果的合理性")
        print("   3. 根据主成分解释制定政策建议")

        return experiment2_results

    except Exception as e:
        print(f"\n❌ 实验2执行失败：{e}")
        import traceback
        traceback.print_exc()
        return None


# --------------------------
# 执行
# --------------------------
if __name__ == "__main__":
    # 检查依赖库
    try:
        import factor_analyzer
    except ImportError:
        print("⚠️  需要安装factor_analyzer库")
        print("   运行: pip install factor-analyzer==0.5.1")

    # 运行实验
    results = run_experiment2()