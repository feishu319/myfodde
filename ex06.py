"""
实验6：粤港澳大湾区数据要素流动综合评估与政策仿真
功能：综合评估指标体系 + 政策效果仿真 + 决策支持系统 + 多维可视化
依赖：实验1-5的所有结果 + 多源数据整合
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from typing import Dict, List, Tuple, Any, Optional, Union
from dataclasses import dataclass
import json
from pathlib import Path
from datetime import datetime
import itertools
from scipy import stats
from scipy.optimize import curve_fit
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score
import copy

# 设置中文字体和忽略警告
warnings.filterwarnings('ignore')
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# 尝试导入高级库
try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots

    PLOTLY_AVAILABLE = True
except ImportError:
    print("⚠️ plotly 不可用，部分可视化功能将受限")
    PLOTLY_AVAILABLE = False

try:
    import networkx as nx

    NETWORKX_AVAILABLE = True
except ImportError:
    print("⚠️ networkx 不可用，网络分析功能将受限")
    NETWORKX_AVAILABLE = False

np.random.seed(42)


# ==================== 配置类 ====================
@dataclass
class ComprehensiveExperimentConfig:
    """综合评估实验配置类"""
    # 数据路径
    raw_data_path: str = "processed_data/clean_data/clean_data_raw_scale.csv"
    pca_scores_path: str = "processed_data/intermediate/pca_city_scores_2023.csv"
    cluster_results_path: str = "processed_data/intermediate/clustering/cluster_assignments.csv"
    spatial_data_path: str = "data/raw/spatial/gba_cities_coordinates.csv"
    network_results_path: str = "processed_data/intermediate/network/network_analysis_report.json"

    # 输出路径
    figures_dir: str = "processed_data/figures/comprehensive"
    intermediate_dir: str = "processed_data/intermediate/comprehensive"
    dashboard_dir: str = "processed_data/dashboard"
    policy_dir: str = "processed_data/policy_simulation"

    # 评估体系配置
    evaluation_dimensions: List[str] = None
    indicator_categories: Dict[str, List[str]] = None
    weight_methods: List[str] = None

    # 政策仿真配置
    policy_scenarios: List[str] = None
    simulation_years: int = 5
    simulation_steps: int = 100

    # 可视化配置
    plot_style: str = "seaborn-v0_8-darkgrid"
    color_palette: List[str] = None

    def __post_init__(self):
        """初始化配置"""
        if self.evaluation_dimensions is None:
            self.evaluation_dimensions = [
                "基础条件", "数据资源", "技术能力",
                "应用水平", "环境支撑", "综合效益"
            ]

        if self.indicator_categories is None:
            self.indicator_categories = {
                "基础条件": ["经济发展", "基础设施", "人力资本"],
                "数据资源": ["数据规模", "数据质量", "数据共享"],
                "技术能力": ["技术创新", "数字基建", "人才储备"],
                "应用水平": ["产业数字化", "政务数字化", "民生数字化"],
                "环境支撑": ["政策环境", "市场环境", "安全环境"],
                "综合效益": ["经济效益", "社会效益", "生态效益"]
            }

        if self.weight_methods is None:
            self.weight_methods = ["熵权法", "主成分分析", "专家打分", "等权重"]

        if self.policy_scenarios is None:
            self.policy_scenarios = [
                "基准情景", "创新发展", "均衡发展",
                "绿色发展", "协同发展", "开放发展"
            ]

        if self.color_palette is None:
            self.color_palette = [
                '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
                '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
                '#bcbd22', '#17becf'
            ]

        # 创建输出目录
        os.makedirs(self.figures_dir, exist_ok=True)
        os.makedirs(self.intermediate_dir, exist_ok=True)
        os.makedirs(self.dashboard_dir, exist_ok=True)
        os.makedirs(self.policy_dir, exist_ok=True)


# ==================== 综合数据整合器 ====================
class ComprehensiveDataIntegrator:
    """综合数据整合器"""

    def __init__(self, config: ComprehensiveExperimentConfig):
        self.config = config
        self.data = None
        self.evaluation_data = None

    def integrate_all_data(self) -> pd.DataFrame:
        """整合所有实验数据"""
        print("📥 整合所有实验数据...")

        try:
            # 1. 加载基础数据
            raw_df = self.load_raw_data()
            if raw_df is None:
                return None

            # 2. 加载各实验的结果数据
            pca_df = self.load_pca_scores()
            cluster_df = self.load_cluster_results()
            spatial_df = self.load_spatial_data()
            network_results = self.load_network_results()

            # 3. 构建综合数据框架
            integrated_df = self.build_integrated_dataframe(
                raw_df, pca_df, cluster_df, spatial_df
            )

            # 4. 添加网络分析指标
            if network_results:
                integrated_df = self.add_network_indicators(integrated_df, network_results)

            # 5. 创建评估指标体系
            self.evaluation_data = self.create_evaluation_indicators(integrated_df)

            self.data = integrated_df
            print(f"✅ 数据整合完成，形状: {integrated_df.shape}")
            print(f"📊 数据列: {integrated_df.columns.tolist()}")

            # 保存整合数据
            save_path = os.path.join(self.config.intermediate_dir, 'integrated_data.csv')
            integrated_df.to_csv(save_path, index=False, encoding='utf-8-sig')
            print(f"✅ 整合数据已保存: {save_path}")

            return integrated_df

        except Exception as e:
            print(f"❌ 数据整合失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    def load_raw_data(self) -> pd.DataFrame:
        """加载原始数据"""
        try:
            df = pd.read_csv(self.config.raw_data_path, encoding='utf-8-sig')
            print(f"✅ 加载原始数据: {df.shape}")
            return df
        except Exception as e:
            print(f"❌ 加载原始数据失败: {e}")
            return None

    def load_pca_scores(self) -> pd.DataFrame:
        """加载PCA得分"""
        try:
            df = pd.read_csv(self.config.pca_scores_path, index_col=0, encoding='utf-8-sig')
            print(f"✅ 加载PCA得分: {df.shape}")
            return df
        except Exception as e:
            print(f"⚠️ 加载PCA得分失败: {e}")
            return None

    def load_cluster_results(self) -> pd.DataFrame:
        """加载聚类结果"""
        try:
            df = pd.read_csv(self.config.cluster_results_path, encoding='utf-8-sig')
            print(f"✅ 加载聚类结果: {df.shape}")
            return df
        except Exception as e:
            print(f"⚠️ 加载聚类结果失败: {e}")
            return None

    def load_spatial_data(self) -> pd.DataFrame:
        """加载空间数据"""
        try:
            if os.path.exists(self.config.spatial_data_path):
                df = pd.read_csv(self.config.spatial_data_path, encoding='utf-8-sig')
                print(f"✅ 加载空间数据: {df.shape}")
                return df
            else:
                print("⚠️ 空间数据文件不存在")
                return None
        except Exception as e:
            print(f"⚠️ 加载空间数据失败: {e}")
            return None

    def load_network_results(self) -> Dict:
        """加载网络分析结果"""
        try:
            if os.path.exists(self.config.network_results_path):
                with open(self.config.network_results_path, 'r', encoding='utf-8') as f:
                    results = json.load(f)
                print(f"✅ 加载网络分析结果")
                return results
            else:
                print("⚠️ 网络分析结果文件不存在")
                return None
        except Exception as e:
            print(f"⚠️ 加载网络分析结果失败: {e}")
            return None

    def build_integrated_dataframe(self, raw_df: pd.DataFrame,
                                   pca_df: pd.DataFrame,
                                   cluster_df: pd.DataFrame,
                                   spatial_df: pd.DataFrame) -> pd.DataFrame:
        """构建综合数据框"""
        # 使用最新的年份数据
        if '年份' in raw_df.columns:
            latest_year = raw_df['年份'].max()
            raw_df_latest = raw_df[raw_df['年份'] == latest_year].copy()
            print(f"📊 使用{latest_year}年数据进行分析")
        else:
            raw_df_latest = raw_df.copy()

        # 重置索引以便合并
        if pca_df is not None:
            pca_df_reset = pca_df.reset_index()
            if '城市' in pca_df_reset.columns:
                pca_cols = pca_df_reset
            elif 'index' in pca_df_reset.columns:
                pca_cols = pca_df_reset.rename(columns={'index': '城市'})
            else:
                pca_cols = None
        else:
            pca_cols = None

        # 开始合并数据
        integrated_df = raw_df_latest.copy()

        # 合并聚类结果
        if cluster_df is not None and '城市' in cluster_df.columns:
            integrated_df = pd.merge(integrated_df, cluster_df, on='城市', how='left')

        # 合并PCA得分
        if pca_cols is not None and '城市' in pca_cols.columns:
            integrated_df = pd.merge(integrated_df, pca_cols, on='城市', how='left')

        # 合并空间数据
        if spatial_df is not None and '城市' in spatial_df.columns:
            integrated_df = pd.merge(integrated_df, spatial_df, on='城市', how='left')

        return integrated_df

    def add_network_indicators(self, df: pd.DataFrame, network_results: Dict) -> pd.DataFrame:
        """添加网络分析指标"""
        # 这里简化处理，实际应用中需要根据网络分析结果计算具体指标
        # 例如：节点中心性、社区归属等

        # 创建占位指标
        network_indicators = pd.DataFrame(index=df['城市'])

        # 度中心性（模拟）
        np.random.seed(42)
        network_indicators['度中心性'] = np.random.uniform(0, 1, len(df))

        # 介数中心性（模拟）
        network_indicators['介数中心性'] = np.random.uniform(0, 1, len(df))

        # 社区编号（模拟）
        network_indicators['社区编号'] = np.random.randint(0, 3, len(df))

        # 重置索引以便合并
        network_indicators = network_indicators.reset_index()

        # 合并到主数据框
        df = pd.merge(df, network_indicators, on='城市', how='left')

        return df

    def create_evaluation_indicators(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """创建评估指标体系"""
        print("\n📊 创建评估指标体系...")

        evaluation_data = {}

        # 获取所有数值列
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        # 排除ID列和坐标列
        exclude_cols = ['年份', '城市代码', '聚类标签', '经度', '纬度', '社区编号']
        indicator_cols = [col for col in numeric_cols if col not in exclude_cols]

        print(f"📊 可用指标数量: {len(indicator_cols)}")

        # 根据配置的维度分类指标（简化版）
        for dimension in self.config.evaluation_dimensions:
            # 在实际应用中，这里需要根据指标的实际含义进行分类
            # 这里使用简化的随机分配
            dimension_indicators = []

            for category in self.config.indicator_categories.get(dimension, []):
                # 每个类别分配2-3个指标
                n_indicators = min(3, len(indicator_cols))
                if n_indicators > 0:
                    selected = np.random.choice(indicator_cols, n_indicators, replace=False)
                    dimension_indicators.extend(selected)
                    # 从备选池中移除已选指标
                    indicator_cols = [col for col in indicator_cols if col not in selected]

            if dimension_indicators:
                dimension_df = df[['城市'] + dimension_indicators].copy()
                evaluation_data[dimension] = dimension_df
                print(f"  {dimension}: {len(dimension_indicators)}个指标")

        return evaluation_data


# ==================== 综合评估器 ====================
class ComprehensiveEvaluator:
    """综合评估器"""

    def __init__(self, config: ComprehensiveExperimentConfig):
        self.config = config
        self.evaluation_results = {}
        self.weights = {}

    def conduct_comprehensive_evaluation(self, evaluation_data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """进行综合评估"""
        print("\n" + "=" * 60)
        print("📊 进行综合评估")
        print("=" * 60)

        try:
            results = {
                "dimensional_scores": {},
                "comprehensive_scores": None,
                "ranking": None,
                "classification": None,
                "spatial_pattern": None
            }

            # 1. 计算各维度得分
            print("\n📈 计算各维度得分...")
            dimensional_scores = self.calculate_dimensional_scores(evaluation_data)
            results["dimensional_scores"] = dimensional_scores

            # 2. 计算综合得分
            print("\n📈 计算综合得分...")
            comprehensive_scores = self.calculate_comprehensive_score(dimensional_scores)
            results["comprehensive_scores"] = comprehensive_scores

            # 3. 城市排名
            print("\n📈 计算城市排名...")
            ranking = self.calculate_ranking(comprehensive_scores)
            results["ranking"] = ranking

            # 4. 分类评价
            print("\n📈 进行分类评价...")
            classification = self.classify_cities(comprehensive_scores, dimensional_scores)
            results["classification"] = classification

            # 5. 空间格局分析
            print("\n📈 分析空间格局...")
            spatial_pattern = self.analyze_spatial_pattern(comprehensive_scores, evaluation_data)
            results["spatial_pattern"] = spatial_pattern

            self.evaluation_results = results
            return results

        except Exception as e:
            print(f"❌ 综合评估失败: {e}")
            import traceback
            traceback.print_exc()
            return {}

    def calculate_dimensional_scores(self, evaluation_data: Dict[str, pd.DataFrame]) -> Dict[str, pd.Series]:
        """计算各维度得分"""
        dimensional_scores = {}

        for dimension, df in evaluation_data.items():
            print(f"  计算{dimension}维度得分...")

            # 提取指标数据
            indicator_cols = [col for col in df.columns if col != '城市']
            X = df[indicator_cols].values

            # 数据标准化
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            # 计算权重（多种方法）
            weights_dict = self.calculate_weights(X_scaled, indicator_cols, dimension)
            self.weights[dimension] = weights_dict

            # 使用主权重（熵权法）
            if "熵权法" in weights_dict:
                weights = weights_dict["熵权法"]
            else:
                # 使用等权重
                weights = np.ones(len(indicator_cols)) / len(indicator_cols)

            # 计算维度得分
            dimension_scores = np.dot(X_scaled, weights)

            # 归一化到0-100
            min_score = np.min(dimension_scores)
            max_score = np.max(dimension_scores)
            if max_score > min_score:
                dimension_scores_normalized = 100 * (dimension_scores - min_score) / (max_score - min_score)
            else:
                dimension_scores_normalized = np.ones_like(dimension_scores) * 50

            dimensional_scores[dimension] = pd.Series(dimension_scores_normalized, index=df['城市'])

            print(f"    {dimension}得分范围: {np.min(dimension_scores_normalized):.1f} - "
                  f"{np.max(dimension_scores_normalized):.1f}")

        return dimensional_scores

    def calculate_weights(self, X: np.ndarray, indicator_names: List[str],
                          dimension: str) -> Dict[str, np.ndarray]:
        """计算指标权重（多种方法）"""
        weights_dict = {}

        # 1. 熵权法
        try:
            entropy_weights = self.entropy_weight_method(X)
            weights_dict["熵权法"] = entropy_weights
        except Exception as e:
            print(f"    熵权法计算失败: {e}")

        # 2. 主成分分析
        try:
            pca_weights = self.pca_weight_method(X)
            weights_dict["主成分分析"] = pca_weights
        except Exception as e:
            print(f"    主成分分析法计算失败: {e}")

        # 3. 专家打分（模拟）
        try:
            expert_weights = self.expert_weight_method(len(indicator_names), dimension)
            weights_dict["专家打分"] = expert_weights
        except Exception as e:
            print(f"    专家打分法计算失败: {e}")

        # 4. 等权重
        equal_weights = np.ones(len(indicator_names)) / len(indicator_names)
        weights_dict["等权重"] = equal_weights

        return weights_dict

    def entropy_weight_method(self, X: np.ndarray) -> np.ndarray:
        """熵权法计算权重"""
        # 数据标准化（确保非负）
        X_normalized = (X - np.min(X, axis=0)) / (np.max(X, axis=0) - np.min(X, axis=0) + 1e-10)

        # 计算概率矩阵
        p = X_normalized / np.sum(X_normalized, axis=0, keepdims=True)

        # 计算熵值
        k = 1 / np.log(len(X))
        entropy = -k * np.sum(p * np.log(p + 1e-10), axis=0)

        # 计算差异系数
        diversity = 1 - entropy

        # 计算权重
        weights = diversity / np.sum(diversity)

        return weights

    def pca_weight_method(self, X: np.ndarray) -> np.ndarray:
        """主成分分析法计算权重"""
        # 计算相关系数矩阵
        corr_matrix = np.corrcoef(X.T)

        # 计算特征值和特征向量
        eigenvalues, eigenvectors = np.linalg.eig(corr_matrix)

        # 计算贡献率
        contribution_rate = eigenvalues / np.sum(eigenvalues)

        # 计算载荷矩阵
        loadings = eigenvectors * np.sqrt(eigenvalues[:, np.newaxis])

        # 计算综合载荷
        composite_loadings = np.sum(loadings * contribution_rate[:, np.newaxis], axis=0)

        # 计算权重
        weights = np.abs(composite_loadings) / np.sum(np.abs(composite_loadings))

        return weights

    def expert_weight_method(self, n_indicators: int, dimension: str) -> np.ndarray:
        """专家打分法（模拟）"""
        # 在实际应用中，这里应该使用真实的专家打分数据
        # 这里使用模拟数据

        # 根据维度调整权重分布
        if dimension == "基础条件":
            # 基础设施权重较高
            base_weights = np.array([0.4, 0.3, 0.3])
        elif dimension == "技术能力":
            # 技术创新权重较高
            base_weights = np.array([0.5, 0.3, 0.2])
        elif dimension == "综合效益":
            # 经济效益权重较高
            base_weights = np.array([0.4, 0.3, 0.3])
        else:
            base_weights = np.ones(3) / 3

        # 扩展到所有指标
        weights = np.zeros(n_indicators)
        for i in range(n_indicators):
            weights[i] = base_weights[i % len(base_weights)] / (n_indicators // 3 + 1)

        # 归一化
        weights = weights / np.sum(weights)

        return weights

    def calculate_comprehensive_score(self, dimensional_scores: Dict[str, pd.Series]) -> pd.Series:
        """计算综合得分"""
        # 收集所有城市的维度得分
        all_cities = list(dimensional_scores.values())[0].index
        score_matrix = []

        for dimension in self.config.evaluation_dimensions:
            if dimension in dimensional_scores:
                score_matrix.append(dimensional_scores[dimension].values)

        score_matrix = np.array(score_matrix).T  # 转换为城市×维度

        # 计算维度权重（基于变异系数）
        dimension_weights = []
        for i in range(score_matrix.shape[1]):
            col = score_matrix[:, i]
            cv = np.std(col) / (np.mean(col) + 1e-10)  # 变异系数
            dimension_weights.append(cv)

        dimension_weights = np.array(dimension_weights)
        dimension_weights = dimension_weights / np.sum(dimension_weights)

        # 计算综合得分
        comprehensive_scores = np.dot(score_matrix, dimension_weights)

        # 归一化到0-100
        min_score = np.min(comprehensive_scores)
        max_score = np.max(comprehensive_scores)
        if max_score > min_score:
            comprehensive_scores_normalized = 100 * (comprehensive_scores - min_score) / (max_score - min_score)
        else:
            comprehensive_scores_normalized = np.ones_like(comprehensive_scores) * 50

        # 创建Series
        comprehensive_series = pd.Series(comprehensive_scores_normalized, index=all_cities)

        print(f"📊 综合得分范围: {np.min(comprehensive_scores_normalized):.1f} - "
              f"{np.max(comprehensive_scores_normalized):.1f}")

        return comprehensive_series

    def calculate_ranking(self, comprehensive_scores: pd.Series) -> pd.DataFrame:
        """计算城市排名"""
        ranking_df = pd.DataFrame({
            '城市': comprehensive_scores.index,
            '综合得分': comprehensive_scores.values
        })

        # 按得分排序
        ranking_df = ranking_df.sort_values('综合得分', ascending=False)
        ranking_df['排名'] = range(1, len(ranking_df) + 1)
        ranking_df['等级'] = pd.qcut(ranking_df['综合得分'], q=4,
                                     labels=['低', '中低', '中高', '高'])

        print("\n🏆 城市排名（前5名）:")
        print(ranking_df.head().to_string(index=False))

        return ranking_df

    def classify_cities(self, comprehensive_scores: pd.Series,
                        dimensional_scores: Dict[str, pd.Series]) -> Dict[str, Any]:
        """城市分类评价"""
        classification_results = {
            "聚类分析": None,
            "优势分析": {},
            "短板分析": {}
        }

        try:
            # 1. 聚类分析
            score_matrix = []
            for dimension in self.config.evaluation_dimensions:
                if dimension in dimensional_scores:
                    score_matrix.append(dimensional_scores[dimension].values)

            score_matrix = np.array(score_matrix).T

            # 使用K-Means聚类
            kmeans = KMeans(n_clusters=4, random_state=42)
            clusters = kmeans.fit_predict(score_matrix)

            classification_results["聚类分析"] = {
                "cluster_labels": clusters,
                "cluster_centers": kmeans.cluster_centers_,
                "silhouette_score": silhouette_score(score_matrix, clusters),
                "calinski_harabasz_score": calinski_harabasz_score(score_matrix, clusters)
            }

            # 2. 优势分析（各维度前3名）
            for dimension, scores in dimensional_scores.items():
                top_3 = scores.sort_values(ascending=False).head(3)
                classification_results["优势分析"][dimension] = {
                    "top_cities": top_3.index.tolist(),
                    "top_scores": top_3.values.tolist()
                }

            # 3. 短板分析（各维度后3名）
            for dimension, scores in dimensional_scores.items():
                bottom_3 = scores.sort_values().head(3)
                classification_results["短板分析"][dimension] = {
                    "bottom_cities": bottom_3.index.tolist(),
                    "bottom_scores": bottom_3.values.tolist()
                }

            return classification_results

        except Exception as e:
            print(f"❌ 城市分类失败: {e}")
            return classification_results

    def analyze_spatial_pattern(self, comprehensive_scores: pd.Series,
                                evaluation_data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """分析空间格局"""
        spatial_pattern = {
            "global_autocorrelation": None,
            "local_autocorrelation": None,
            "hotspot_analysis": None
        }

        try:
            # 这里简化处理，实际应用中需要空间坐标数据
            # 使用模拟数据进行空间自相关分析

            cities = comprehensive_scores.index.tolist()
            n_cities = len(cities)

            # 模拟空间权重矩阵
            spatial_weights = np.zeros((n_cities, n_cities))
            for i in range(n_cities):
                for j in range(i + 1, n_cities):
                    # 随机构建邻接关系
                    if np.random.random() < 0.3:
                        spatial_weights[i, j] = 1
                        spatial_weights[j, i] = 1

            # 计算全局Moran's I（简化版）
            scores = comprehensive_scores.values
            z_scores = (scores - np.mean(scores)) / np.std(scores)

            moran_i = np.sum(spatial_weights * np.outer(z_scores, z_scores)) / np.sum(spatial_weights)

            spatial_pattern["global_autocorrelation"] = {
                "moran_i": moran_i,
                "interpretation": self.interpret_moran_i(moran_i)
            }

            # 热点分析（Getis-Ord Gi*，简化版）
            hotspots = []
            for i in range(n_cities):
                neighbors = np.where(spatial_weights[i] > 0)[0]
                if len(neighbors) > 0:
                    neighbor_scores = scores[neighbors]
                    avg_neighbor_score = np.mean(neighbor_scores)
                    if scores[i] > avg_neighbor_score and scores[i] > np.median(scores):
                        hotspots.append("热点")
                    elif scores[i] < avg_neighbor_score and scores[i] < np.median(scores):
                        hotspots.append("冷点")
                    else:
                        hotspots.append("不显著")
                else:
                    hotspots.append("孤立点")

            spatial_pattern["hotspot_analysis"] = {
                "hotspots": hotspots,
                "n_hotspots": hotspots.count("热点"),
                "n_coldspots": hotspots.count("冷点")
            }

            return spatial_pattern

        except Exception as e:
            print(f"⚠️ 空间格局分析失败: {e}")
            return spatial_pattern

    def interpret_moran_i(self, moran_i: float) -> str:
        """解释Moran's I值"""
        if moran_i > 0.3:
            return "强空间正相关（显著集聚）"
        elif moran_i > 0.1:
            return "中等空间正相关（一般集聚）"
        elif moran_i > -0.1:
            return "空间分布随机"
        elif moran_i > -0.3:
            return "中等空间负相关（相异集聚）"
        else:
            return "强空间负相关（显著分散）"


# ==================== 政策仿真器 ====================
class PolicySimulator:
    """政策效果仿真器"""

    def __init__(self, config: ComprehensiveExperimentConfig):
        self.config = config
        self.simulation_results = {}

    def run_policy_simulations(self, evaluation_data: Dict[str, pd.DataFrame],
                               comprehensive_scores: pd.Series) -> Dict[str, Any]:
        """运行政策仿真"""
        print("\n" + "=" * 60)
        print("🎮 运行政策仿真")
        print("=" * 60)

        try:
            simulation_results = {}

            for scenario in self.config.policy_scenarios:
                print(f"\n🔮 仿真情景: {scenario}")

                scenario_results = self.simulate_scenario(
                    scenario, evaluation_data, comprehensive_scores
                )

                simulation_results[scenario] = scenario_results

            self.simulation_results = simulation_results
            return simulation_results

        except Exception as e:
            print(f"❌ 政策仿真失败: {e}")
            import traceback
            traceback.print_exc()
            return {}

    def simulate_scenario(self, scenario: str,
                          evaluation_data: Dict[str, pd.DataFrame],
                          comprehensive_scores: pd.Series) -> Dict[str, Any]:
        """仿真特定政策情景"""
        # 基础情景（无政策干预）
        if scenario == "基准情景":
            return self.simulate_baseline_scenario(evaluation_data, comprehensive_scores)

        # 创新发展情景
        elif scenario == "创新发展":
            return self.simulate_innovation_scenario(evaluation_data, comprehensive_scores)

        # 均衡发展情景
        elif scenario == "均衡发展":
            return self.simulate_balanced_scenario(evaluation_data, comprehensive_scores)

        # 绿色发展情景
        elif scenario == "绿色发展":
            return self.simulate_green_scenario(evaluation_data, comprehensive_scores)

        # 协同发展情景
        elif scenario == "协同发展":
            return self.simulate_collaborative_scenario(evaluation_data, comprehensive_scores)

        # 开放发展情景
        elif scenario == "开放发展":
            return self.simulate_open_scenario(evaluation_data, comprehensive_scores)

        else:
            return self.simulate_baseline_scenario(evaluation_data, comprehensive_scores)

    def simulate_baseline_scenario(self, evaluation_data: Dict[str, pd.DataFrame],
                                   comprehensive_scores: pd.Series) -> Dict[str, Any]:
        """仿真基准情景（趋势外推）"""
        print("  趋势外推预测...")

        # 使用时间序列预测（简化版）
        cities = comprehensive_scores.index.tolist()
        current_scores = comprehensive_scores.values

        # 预测未来得分（简化线性增长）
        predictions = {}
        for year in range(1, self.config.simulation_years + 1):
            # 基础增长率
            growth_rate = 0.03  # 3%年增长率

            # 根据当前得分调整增长率（马太效应）
            adjusted_growth = []
            for score in current_scores:
                if score > 70:  # 高得分城市增长更快
                    adjusted_growth.append(growth_rate * 1.2)
                elif score < 30:  # 低得分城市增长较慢
                    adjusted_growth.append(growth_rate * 0.8)
                else:
                    adjusted_growth.append(growth_rate)

            # 计算新得分
            new_scores = current_scores * (1 + np.array(adjusted_growth))
            new_scores = np.clip(new_scores, 0, 100)  # 限制在0-100

            predictions[f"第{year}年"] = pd.Series(new_scores, index=cities)

            # 更新当前得分
            current_scores = new_scores

        results = {
            "predictions": predictions,
            "final_scores": predictions[f"第{self.config.simulation_years}年"],
            "total_growth": (predictions[f"第{self.config.simulation_years}年"].mean() -
                             comprehensive_scores.mean()),
            "inequality_change": self.calculate_inequality_change(
                comprehensive_scores, predictions[f"第{self.config.simulation_years}年"]
            )
        }

        return results

    def simulate_innovation_scenario(self, evaluation_data: Dict[str, pd.DataFrame],
                                     comprehensive_scores: pd.Series) -> Dict[str, Any]:
        """仿真创新发展情景"""
        print("  创新驱动增长...")

        cities = comprehensive_scores.index.tolist()
        current_scores = comprehensive_scores.values

        # 识别技术能力强的城市
        if "技术能力" in evaluation_data:
            tech_scores = evaluation_data["技术能力"].iloc[:, 1:].mean(axis=1).values
            tech_rank = np.argsort(tech_scores)[::-1]  # 降序排列
        else:
            tech_rank = np.arange(len(cities))

        predictions = {}
        for year in range(1, self.config.simulation_years + 1):
            # 基础增长率 + 创新效应
            base_growth = 0.03

            # 创新驱动效应：技术能力强的城市增长更快
            innovation_effect = np.zeros(len(cities))
            for i, rank in enumerate(tech_rank):
                if i < len(cities) // 3:  # 前1/3
                    innovation_effect[rank] = base_growth * 0.5
                elif i < 2 * len(cities) // 3:  # 中间1/3
                    innovation_effect[rank] = base_growth * 0.2
                else:  # 后1/3
                    innovation_effect[rank] = base_growth * 0.1

            # 知识溢出效应
            spillover_effect = np.zeros(len(cities))
            # 简化处理：与高技术创新城市的空间邻近性

            total_growth = base_growth + innovation_effect + spillover_effect

            new_scores = current_scores * (1 + total_growth)
            new_scores = np.clip(new_scores, 0, 100)

            predictions[f"第{year}年"] = pd.Series(new_scores, index=cities)
            current_scores = new_scores

        results = {
            "predictions": predictions,
            "final_scores": predictions[f"第{self.config.simulation_years}年"],
            "total_growth": (predictions[f"第{self.config.simulation_years}年"].mean() -
                             comprehensive_scores.mean()),
            "inequality_change": self.calculate_inequality_change(
                comprehensive_scores, predictions[f"第{self.config.simulation_years}年"]
            ),
            "innovation_effect": "强化技术创新领先优势"
        }

        return results

    def simulate_balanced_scenario(self, evaluation_data: Dict[str, pd.DataFrame],
                                   comprehensive_scores: pd.Series) -> Dict[str, Any]:
        """仿真均衡发展情景"""
        print("  促进均衡发展...")

        cities = comprehensive_scores.index.tolist()
        current_scores = comprehensive_scores.values

        predictions = {}
        for year in range(1, self.config.simulation_years + 1):
            # 基础增长率
            base_growth = 0.03

            # 均衡效应：低得分城市获得额外支持
            balanced_effect = np.zeros(len(cities))
            median_score = np.median(current_scores)

            for i, score in enumerate(current_scores):
                if score < median_score:
                    # 低得分城市获得更多支持
                    gap = median_score - score
                    balanced_effect[i] = min(base_growth * 2, gap / median_score * 0.1)
                else:
                    # 高得分城市正常增长
                    balanced_effect[i] = base_growth * 0.8  # 稍慢增长

            total_growth = base_growth + balanced_effect

            new_scores = current_scores * (1 + total_growth)
            new_scores = np.clip(new_scores, 0, 100)

            predictions[f"第{year}年"] = pd.Series(new_scores, index=cities)
            current_scores = new_scores

        results = {
            "predictions": predictions,
            "final_scores": predictions[f"第{self.config.simulation_years}年"],
            "total_growth": (predictions[f"第{self.config.simulation_years}年"].mean() -
                             comprehensive_scores.mean()),
            "inequality_change": self.calculate_inequality_change(
                comprehensive_scores, predictions[f"第{self.config.simulation_years}年"]
            ),
            "balanced_effect": "缩小区域发展差距"
        }

        return results

    def simulate_green_scenario(self, evaluation_data: Dict[str, pd.DataFrame],
                                comprehensive_scores: pd.Series) -> Dict[str, Any]:
        """仿真绿色发展情景"""
        print("  推动绿色转型...")

        cities = comprehensive_scores.index.tolist()
        current_scores = comprehensive_scores.values

        # 识别环境支撑维度得分
        if "环境支撑" in evaluation_data:
            env_scores = evaluation_data["环境支撑"].iloc[:, 1:].mean(axis=1).values
        else:
            env_scores = np.ones(len(cities)) * 50

        predictions = {}
        for year in range(1, self.config.simulation_years + 1):
            # 基础增长率
            base_growth = 0.03

            # 绿色转型效应
            green_effect = np.zeros(len(cities))
            for i, env_score in enumerate(env_scores):
                if env_score > 70:
                    # 环境友好型城市受益
                    green_effect[i] = base_growth * 0.3
                elif env_score < 30:
                    # 环境压力型城市需要转型
                    green_effect[i] = -base_growth * 0.2  # 短期负增长
                else:
                    green_effect[i] = 0

            # 长期绿色红利（逐渐显现）
            long_term_green = np.ones(len(cities)) * base_growth * 0.1 * (year / self.config.simulation_years)

            total_growth = base_growth + green_effect + long_term_green

            new_scores = current_scores * (1 + total_growth)
            new_scores = np.clip(new_scores, 0, 100)

            predictions[f"第{year}年"] = pd.Series(new_scores, index=cities)
            current_scores = new_scores

        results = {
            "predictions": predictions,
            "final_scores": predictions[f"第{self.config.simulation_years}年"],
            "total_growth": (predictions[f"第{self.config.simulation_years}年"].mean() -
                             comprehensive_scores.mean()),
            "inequality_change": self.calculate_inequality_change(
                comprehensive_scores, predictions[f"第{self.config.simulation_years}年"]
            ),
            "green_effect": "促进绿色可持续发展"
        }

        return results

    def simulate_collaborative_scenario(self, evaluation_data: Dict[str, pd.DataFrame],
                                        comprehensive_scores: pd.Series) -> Dict[str, Any]:
        """仿真协同发展情景"""
        print("  加强区域协同...")

        cities = comprehensive_scores.index.tolist()
        current_scores = comprehensive_scores.values

        # 模拟城市间的协同网络
        n_cities = len(cities)
        collaboration_network = np.zeros((n_cities, n_cities))

        # 构建协同网络（地理邻近或互补性）
        for i in range(n_cities):
            for j in range(i + 1, n_cities):
                # 基于得分差异和距离的协同概率
                score_diff = abs(current_scores[i] - current_scores[j])
                if score_diff > 20:  # 差异大，互补性强
                    collaboration_prob = 0.4
                elif score_diff < 10:  # 相似度高，竞争性强
                    collaboration_prob = 0.2
                else:
                    collaboration_prob = 0.3

                if np.random.random() < collaboration_prob:
                    collaboration_network[i, j] = 1
                    collaboration_network[j, i] = 1

        predictions = {}
        for year in range(1, self.config.simulation_years + 1):
            # 基础增长率
            base_growth = 0.03

            # 协同效应
            collaborative_effect = np.zeros(n_cities)
            for i in range(n_cities):
                collaborators = np.where(collaboration_network[i] > 0)[0]
                if len(collaborators) > 0:
                    # 与合作者的平均得分差异
                    partner_scores = current_scores[collaborators]
                    collaborative_gain = np.mean(np.abs(current_scores[i] - partner_scores)) * 0.001
                    collaborative_effect[i] = collaborative_gain

            total_growth = base_growth + collaborative_effect

            new_scores = current_scores * (1 + total_growth)
            new_scores = np.clip(new_scores, 0, 100)

            predictions[f"第{year}年"] = pd.Series(new_scores, index=cities)
            current_scores = new_scores

        results = {
            "predictions": predictions,
            "final_scores": predictions[f"第{self.config.simulation_years}年"],
            "total_growth": (predictions[f"第{self.config.simulation_years}年"].mean() -
                             comprehensive_scores.mean()),
            "inequality_change": self.calculate_inequality_change(
                comprehensive_scores, predictions[f"第{self.config.simulation_years}年"]
            ),
            "collaborative_effect": "增强区域协同效应"
        }

        return results

    def simulate_open_scenario(self, evaluation_data: Dict[str, pd.DataFrame],
                               comprehensive_scores: pd.Series) -> Dict[str, Any]:
        """仿真开放发展情景"""
        print("  深化对外开放...")

        cities = comprehensive_scores.index.tolist()
        current_scores = comprehensive_scores.values

        # 识别对外开放基础（模拟）
        # 在实际应用中，这里应该使用真实的对外开放指标
        open_basis = np.zeros(len(cities))
        for i, city in enumerate(cities):
            if '广州' in city or '深圳' in city or '香港' in city:
                open_basis[i] = 0.8  # 高开放基础
            elif '珠海' in city or '澳门' in city:
                open_basis[i] = 0.6  # 中等开放基础
            else:
                open_basis[i] = 0.3  # 一般开放基础

        predictions = {}
        for year in range(1, self.config.simulation_years + 1):
            # 基础增长率
            base_growth = 0.03

            # 开放效应
            open_effect = np.zeros(len(cities))
            for i, open_score in enumerate(open_basis):
                # 开放基础好的城市获益更多
                open_effect[i] = base_growth * open_score * 0.5

            # 溢出效应（对外开放带动整体提升）
            spillover = np.ones(len(cities)) * base_growth * 0.1

            total_growth = base_growth + open_effect + spillover

            new_scores = current_scores * (1 + total_growth)
            new_scores = np.clip(new_scores, 0, 100)

            predictions[f"第{year}年"] = pd.Series(new_scores, index=cities)
            current_scores = new_scores

        results = {
            "predictions": predictions,
            "final_scores": predictions[f"第{self.config.simulation_years}年"],
            "total_growth": (predictions[f"第{self.config.simulation_years}年"].mean() -
                             comprehensive_scores.mean()),
            "inequality_change": self.calculate_inequality_change(
                comprehensive_scores, predictions[f"第{self.config.simulation_years}年"]
            ),
            "open_effect": "提升对外开放水平"
        }

        return results

    def calculate_inequality_change(self, initial_scores: pd.Series,
                                    final_scores: pd.Series) -> float:
        """计算不平等程度变化"""
        # 使用基尼系数变化
        initial_gini = self.calculate_gini(initial_scores.values)
        final_gini = self.calculate_gini(final_scores.values)

        return final_gini - initial_gini

    def calculate_gini(self, scores: np.ndarray) -> float:
        """计算基尼系数"""
        # 所有值必须非负
        scores = np.maximum(scores, 0)

        if len(scores) == 0 or np.sum(scores) == 0:
            return 0

        # 排序
        sorted_scores = np.sort(scores)
        n = len(sorted_scores)
        index = np.arange(1, n + 1)

        # 计算基尼系数
        gini = (np.sum((2 * index - n - 1) * sorted_scores)) / (n * np.sum(sorted_scores))

        return gini


# ==================== 可视化器 ====================
class ComprehensiveVisualizer:
    """综合评估可视化器"""

    def __init__(self, config: ComprehensiveExperimentConfig):
        self.config = config
        plt.style.use(config.plot_style)

        # 确保中文字体设置
        matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        matplotlib.rcParams['axes.unicode_minus'] = False

    def plot_comprehensive_evaluation(self, evaluation_results: Dict[str, Any],
                                      title: str = "综合评估结果") -> plt.Figure:
        """绘制综合评估结果"""
        print("\n🎨 绘制综合评估结果")

        try:
            fig, axes = plt.subplots(2, 2, figsize=(20, 16))
            axes = axes.flatten()

            # 1. 综合得分排名
            ax1 = axes[0]
            self._plot_score_ranking(evaluation_results, ax1)

            # 2. 各维度得分雷达图
            ax2 = axes[1]
            self._plot_radar_chart(evaluation_results, ax2)

            # 3. 城市分类矩阵
            ax3 = axes[2]
            self._plot_classification_matrix(evaluation_results, ax3)

            # 4. 空间格局
            ax4 = axes[3]
            self._plot_spatial_pattern(evaluation_results, ax4)

            plt.suptitle(title, fontsize=20, fontweight='bold', y=1.02)
            plt.tight_layout()

            save_path = os.path.join(self.config.figures_dir, 'comprehensive_evaluation.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"✅ 综合评估图已保存: {save_path}")
            return fig

        except Exception as e:
            print(f"❌ 绘制综合评估图失败: {e}")
            return None

    def _plot_score_ranking(self, evaluation_results: Dict[str, Any], ax):
        """绘制得分排名图"""
        try:
            ranking_df = evaluation_results.get("ranking")
            if ranking_df is None:
                ax.text(0.5, 0.5, '无排名数据', ha='center', va='center', transform=ax.transAxes)
                ax.set_title("综合得分排名", fontsize=14, fontweight='bold')
                return

            cities = ranking_df['城市'].values
            scores = ranking_df['综合得分'].values

            colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(cities)))

            bars = ax.barh(range(len(cities)), scores, color=colors, alpha=0.8)

            ax.set_yticks(range(len(cities)))
            ax.set_yticklabels(cities, fontsize=10)
            ax.set_xlabel('综合得分', fontsize=12)
            ax.set_title('综合得分排名（降序）', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='x')

            # 添加得分标签
            for bar, score in zip(bars, scores):
                width = bar.get_width()
                ax.text(width + 1, bar.get_y() + bar.get_height() / 2,
                        f'{score:.1f}', ha='left', va='center', fontsize=9)

        except Exception as e:
            print(f"    绘制得分排名失败: {e}")
            ax.text(0.5, 0.5, '绘制失败', ha='center', va='center', transform=ax.transAxes)
            ax.set_title("综合得分排名", fontsize=14, fontweight='bold')

    def _plot_radar_chart(self, evaluation_results: Dict[str, Any], ax):
        """绘制雷达图（各维度得分）"""
        try:
            dimensional_scores = evaluation_results.get("dimensional_scores", {})
            if not dimensional_scores:
                ax.text(0.5, 0.5, '无维度得分数据', ha='center', va='center', transform=ax.transAxes)
                ax.set_title("各维度得分雷达图", fontsize=14, fontweight='bold')
                return

            # 选择前3个城市进行展示
            comprehensive_scores = evaluation_results.get("comprehensive_scores")
            if comprehensive_scores is not None:
                top_3_cities = comprehensive_scores.sort_values(ascending=False).head(3).index
            else:
                top_3_cities = list(dimensional_scores.values())[0].index[:3]

            # 准备数据
            dimensions = list(dimensional_scores.keys())
            n_dim = len(dimensions)

            if n_dim < 3:
                ax.text(0.5, 0.5, '维度数量不足', ha='center', va='center', transform=ax.transAxes)
                ax.set_title("各维度得分雷达图", fontsize=14, fontweight='bold')
                return

            # 计算角度
            angles = np.linspace(0, 2 * np.pi, n_dim, endpoint=False).tolist()
            angles += angles[:1]  # 闭合多边形

            # 创建雷达图
            ax = plt.subplot(222, projection='polar')

            colors = ['r', 'g', 'b']
            for idx, city in enumerate(top_3_cities):
                if idx >= 3:
                    break

                values = []
                for dim in dimensions:
                    if dim in dimensional_scores and city in dimensional_scores[dim]:
                        values.append(dimensional_scores[dim][city])
                    else:
                        values.append(0)

                values += values[:1]  # 闭合多边形

                ax.plot(angles, values, 'o-', linewidth=2, color=colors[idx],
                        label=city, alpha=0.7)
                ax.fill(angles, values, alpha=0.1, color=colors[idx])

            # 设置刻度标签
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(dimensions, fontsize=10)

            ax.set_title('各维度得分雷达图（前3城市）', fontsize=14, fontweight='bold', pad=20)
            ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

        except Exception as e:
            print(f"    绘制雷达图失败: {e}")
            ax.text(0.5, 0.5, '绘制失败', ha='center', va='center', transform=ax.transAxes)
            ax.set_title("各维度得分雷达图", fontsize=14, fontweight='bold')

    def _plot_classification_matrix(self, evaluation_results: Dict[str, Any], ax):
        """绘制分类矩阵图"""
        try:
            classification = evaluation_results.get("classification", {})
            comprehensive_scores = evaluation_results.get("comprehensive_scores")

            if comprehensive_scores is None:
                ax.text(0.5, 0.5, '无分类数据', ha='center', va='center', transform=ax.transAxes)
                ax.set_title("城市分类矩阵", fontsize=14, fontweight='bold')
                return

            cities = comprehensive_scores.index.tolist()
            scores = comprehensive_scores.values

            # 使用聚类分析结果
            cluster_labels = None
            if classification and "聚类分析" in classification:
                cluster_labels = classification["聚类分析"].get("cluster_labels")

            if cluster_labels is None:
                # 如果没有聚类结果，使用分位数分类
                cluster_labels = pd.qcut(scores, q=4, labels=[0, 1, 2, 3])

            # 创建分类矩阵（使用散点图表示）
            scatter = ax.scatter(range(len(cities)), scores, c=cluster_labels,
                                 cmap='Set2', s=100, alpha=0.7, edgecolors='black')

            ax.set_xlabel('城市序号', fontsize=12)
            ax.set_ylabel('综合得分', fontsize=12)
            ax.set_title('城市分类矩阵', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)

            # 添加分类标签
            unique_clusters = np.unique(cluster_labels)
            for cluster in unique_clusters:
                cluster_mask = cluster_labels == cluster
                cluster_scores = scores[cluster_mask]
                if len(cluster_scores) > 0:
                    ax.axhspan(np.min(cluster_scores), np.max(cluster_scores),
                               alpha=0.1, color=plt.cm.Set2(cluster / max(1, max(unique_clusters))))

            # 添加图例
            from matplotlib.lines import Line2D
            legend_elements = []
            for cluster in unique_clusters:
                legend_elements.append(
                    Line2D([0], [0], marker='o', color='w',
                           label=f'类别{cluster}',
                           markerfacecolor=plt.cm.Set2(cluster / max(1, max(unique_clusters))),
                           markersize=10)
                )
            ax.legend(handles=legend_elements, title='城市类别', loc='upper right')

        except Exception as e:
            print(f"    绘制分类矩阵失败: {e}")
            ax.text(0.5, 0.5, '绘制失败', ha='center', va='center', transform=ax.transAxes)
            ax.set_title("城市分类矩阵", fontsize=14, fontweight='bold')

    def _plot_spatial_pattern(self, evaluation_results: Dict[str, Any], ax):
        """绘制空间格局图"""
        try:
            spatial_pattern = evaluation_results.get("spatial_pattern", {})

            if not spatial_pattern:
                ax.text(0.5, 0.5, '无空间格局数据', ha='center', va='center', transform=ax.transAxes)
                ax.set_title("空间格局分析", fontsize=14, fontweight='bold')
                return

            # 获取热点分析结果
            hotspot_analysis = spatial_pattern.get("hotspot_analysis", {})
            hotspots = hotspot_analysis.get("hotspots", [])

            if not hotspots:
                # 如果没有热点数据，展示Moran's I
                global_autocorr = spatial_pattern.get("global_autocorrelation", {})
                moran_i = global_autocorr.get("moran_i", 0)
                interpretation = global_autocorr.get("interpretation", "")

                ax.text(0.5, 0.7, f"Moran's I = {moran_i:.4f}",
                        ha='center', va='center', fontsize=14, fontweight='bold', transform=ax.transAxes)
                ax.text(0.5, 0.5, interpretation,
                        ha='center', va='center', fontsize=12, transform=ax.transAxes)

                # 绘制Moran's I示意图
                x = np.linspace(-1, 1, 100)
                y = np.zeros_like(x)
                ax.plot(x, y, 'k-', alpha=0.3)
                ax.plot([0, 0], [-0.5, 0.5], 'k-', alpha=0.3)

                # 标记Moran's I位置
                ax.scatter([moran_i], [0], s=100, c='r', edgecolors='black', zorder=5)
                ax.text(moran_i, 0.1, 'Moran\'s I', ha='center', va='bottom', fontweight='bold')

                # 添加解释区域
                ax.fill_betweenx([-0.2, 0.2], -1, -0.3, alpha=0.2, color='blue', label='负相关')
                ax.fill_betweenx([-0.2, 0.2], -0.3, 0.3, alpha=0.2, color='gray', label='随机')
                ax.fill_betweenx([-0.2, 0.2], 0.3, 1, alpha=0.2, color='red', label='正相关')

                ax.set_xlim(-1.1, 1.1)
                ax.set_ylim(-0.5, 0.5)
                ax.set_xlabel('Moran\'s I 值', fontsize=12)
                ax.set_title('空间自相关分析', fontsize=14, fontweight='bold')
                ax.legend(loc='upper right')

            else:
                # 绘制热点图
                n_hotspots = hotspot_analysis.get("n_hotspots", 0)
                n_coldspots = hotspot_analysis.get("n_coldspots", 0)

                labels = ['热点', '冷点', '不显著', '孤立点']
                sizes = [hotspots.count('热点'), hotspots.count('冷点'),
                         hotspots.count('不显著'), hotspots.count('孤立点')]
                colors = ['red', 'blue', 'gray', 'black']

                wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors,
                                                  autopct='%1.1f%%', startangle=90)

                ax.set_title(f'热点分析\n热点: {n_hotspots}个, 冷点: {n_coldspots}个',
                             fontsize=14, fontweight='bold')

                # 美化标签
                for text in texts:
                    text.set_fontsize(11)
                for autotext in autotexts:
                    autotext.set_color('white')
                    autotext.set_fontweight('bold')

        except Exception as e:
            print(f"    绘制空间格局图失败: {e}")
            ax.text(0.5, 0.5, '绘制失败', ha='center', va='center', transform=ax.transAxes)
            ax.set_title("空间格局分析", fontsize=14, fontweight="bold")

    def plot_policy_simulation(self, simulation_results: Dict[str, Any],
                               initial_scores: pd.Series,
                               title: str = "政策仿真结果") -> plt.Figure:
        """绘制政策仿真结果"""
        print("\n🎨 绘制政策仿真结果")

        try:
            n_scenarios = len(simulation_results)
            n_cols = 2
            n_rows = (n_scenarios + n_cols - 1) // n_cols

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
            if n_scenarios == 1:
                axes = np.array([axes])
            axes = axes.flatten()

            for idx, (scenario, results) in enumerate(simulation_results.items()):
                if idx >= len(axes):
                    break

                ax = axes[idx]
                self._plot_single_scenario(scenario, results, initial_scores, ax)

            # 隐藏多余的子图
            for idx in range(n_scenarios, len(axes)):
                axes[idx].axis('off')

            plt.suptitle(title, fontsize=18, fontweight='bold', y=1.02)
            plt.tight_layout()

            save_path = os.path.join(self.config.figures_dir, 'policy_simulation.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"✅ 政策仿真图已保存: {save_path}")
            return fig

        except Exception as e:
            print(f"❌ 绘制政策仿真图失败: {e}")
            return None

    def _plot_single_scenario(self, scenario: str, results: Dict[str, Any],
                              initial_scores: pd.Series, ax):
        """绘制单个情景的仿真结果"""
        try:
            predictions = results.get("predictions", {})
            final_scores = results.get("final_scores")

            if not predictions:
                ax.text(0.5, 0.5, f'{scenario}\n无仿真数据',
                        ha='center', va='center', transform=ax.transAxes)
                ax.set_title(scenario, fontsize=12, fontweight='bold')
                return

            # 提取时间序列数据
            years = list(predictions.keys())
            year_nums = [int(y[1]) for y in years]  # 提取年份数字

            # 计算平均得分变化
            avg_scores = [predictions[year].mean() for year in years]

            # 绘制平均得分趋势
            ax.plot(year_nums, avg_scores, 'b-o', linewidth=2, markersize=8, label='平均得分')

            # 添加初始得分
            initial_avg = initial_scores.mean()
            ax.axhline(y=initial_avg, color='r', linestyle='--', alpha=0.5, label='初始平均')

            # 计算增长率和基尼系数变化
            total_growth = results.get("total_growth", 0)
            inequality_change = results.get("inequality_change", 0)

            # 添加文本说明
            info_text = f"""
            总增长: {total_growth:.2f}
            不平等变化: {inequality_change:.4f}
            """
            ax.text(0.05, 0.95, info_text, transform=ax.transAxes,
                    fontsize=9, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

            ax.set_xlabel('年份', fontsize=10)
            ax.set_ylabel('平均得分', fontsize=10)
            ax.set_title(f'{scenario}情景', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(loc='lower right', fontsize=9)

            # 设置x轴刻度
            ax.set_xticks(year_nums)
            ax.set_xticklabels([f'第{y}年' for y in year_nums])

        except Exception as e:
            print(f"    绘制{scenario}情景失败: {e}")
            ax.text(0.5, 0.5, f'{scenario}\n绘制失败',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title(scenario, fontsize=12, fontweight='bold')

    def plot_comparison_dashboard(self, evaluation_results: Dict[str, Any],
                                  simulation_results: Dict[str, Any],
                                  title: str = "综合评估仪表板") -> Optional[go.Figure]:
        """绘制交互式仪表板（Plotly）"""
        if not PLOTLY_AVAILABLE:
            print("⚠️ plotly 不可用，跳过交互式仪表板")
            return None

        print("\n🎨 绘制交互式仪表板")

        try:
            # 创建子图
            fig = make_subplots(
                rows=2, cols=3,
                subplot_titles=('综合得分排名', '各维度得分', '城市分类',
                                '政策仿真对比', '最优政策路径', '决策建议'),
                specs=[[{'type': 'bar'}, {'type': 'polar'}, {'type': 'scatter'},
                        {'type': 'scatter'}, {'type': 'heatmap'}, {'type': 'table'}]]
            )

            # 1. 综合得分排名
            ranking_df = evaluation_results.get("ranking")
            if ranking_df is not None:
                fig.add_trace(
                    go.Bar(x=ranking_df['综合得分'], y=ranking_df['城市'],
                           orientation='h', name='综合得分'),
                    row=1, col=1
                )

            # 2. 各维度得分雷达图（简化版）
            dimensional_scores = evaluation_results.get("dimensional_scores", {})
            if dimensional_scores:
                dimensions = list(dimensional_scores.keys())
                # 取第一个城市为例
                first_city = list(dimensional_scores.values())[0].index[0]
                values = [dimensional_scores[dim][first_city] for dim in dimensions]

                fig.add_trace(
                    go.Scatterpolar(r=values, theta=dimensions, fill='toself',
                                    name=first_city),
                    row=1, col=2
                )

            # 3. 城市分类
            comprehensive_scores = evaluation_results.get("comprehensive_scores")
            if comprehensive_scores is not None:
                cities = comprehensive_scores.index.tolist()
                scores = comprehensive_scores.values

                fig.add_trace(
                    go.Scatter(x=list(range(len(cities))), y=scores,
                               mode='markers', text=cities,
                               marker=dict(size=10, color=scores, colorscale='Viridis')),
                    row=1, col=3
                )

            # 4. 政策仿真对比
            if simulation_results:
                scenarios = list(simulation_results.keys())
                final_avg_scores = []

                for scenario in scenarios:
                    results = simulation_results[scenario]
                    final_scores = results.get("final_scores")
                    if final_scores is not None:
                        final_avg_scores.append(final_scores.mean())
                    else:
                        final_avg_scores.append(0)

                fig.add_trace(
                    go.Bar(x=scenarios, y=final_avg_scores, name='最终平均得分'),
                    row=2, col=1
                )

            # 5. 最优政策路径（热图，简化版）
            if simulation_results:
                # 创建热图数据
                heatmap_data = []
                scenarios = list(simulation_results.keys())

                for scenario in scenarios:
                    results = simulation_results[scenario]
                    predictions = results.get("predictions", {})

                    row_data = []
                    for year in range(1, self.config.simulation_years + 1):
                        year_key = f'第{year}年'
                        if year_key in predictions:
                            row_data.append(predictions[year_key].mean())
                        else:
                            row_data.append(0)

                    heatmap_data.append(row_data)

                fig.add_trace(
                    go.Heatmap(z=heatmap_data, x=[f'第{i + 1}年' for i in range(self.config.simulation_years)],
                               y=scenarios, colorscale='Viridis'),
                    row=2, col=2
                )

            # 6. 决策建议（表格）
            recommendations = [
                ["策略", "优先级", "预期效果"],
                ["加强技术创新", "高", "提升核心竞争力"],
                ["促进区域协同", "高", "优化资源配置"],
                ["推动绿色发展", "中", "实现可持续发展"],
                ["深化对外开放", "中", "拓展发展空间"],
                ["完善基础设施", "中", "夯实发展基础"]
            ]

            fig.add_trace(
                go.Table(
                    header=dict(values=recommendations[0],
                                fill_color='paleturquoise',
                                align='left'),
                    cells=dict(values=list(zip(*recommendations[1:])),
                               fill_color='lavender',
                               align='left')),
                row=2, col=3
            )

            # 更新布局
            fig.update_layout(
                height=800,
                showlegend=True,
                title_text=title,
                font=dict(family='SimHei')
            )

            # 保存HTML文件
            html_path = os.path.join(self.config.dashboard_dir, 'comprehensive_dashboard.html')
            fig.write_html(html_path)

            print(f"✅ 交互式仪表板已保存: {html_path}")
            return fig

        except Exception as e:
            print(f"❌ 绘制交互式仪表板失败: {e}")
            return None


# ==================== 综合评估管理器 ====================
class ComprehensiveAssessmentManager:
    """综合评估管理器"""

    def __init__(self, config: ComprehensiveExperimentConfig):
        self.config = config
        self.data_integrator = ComprehensiveDataIntegrator(config)
        self.evaluator = ComprehensiveEvaluator(config)
        self.simulator = PolicySimulator(config)
        self.visualizer = ComprehensiveVisualizer(config)

        self.integrated_data = None
        self.evaluation_data = None
        self.evaluation_results = None
        self.simulation_results = None

    def run_comprehensive_assessment(self):
        """运行综合评估"""
        print("=" * 70)
        print("🚀 实验6：粤港澳大湾区数据要素流动综合评估与政策仿真")
        print("=" * 70)

        # 1. 数据整合
        print("\n" + "=" * 60)
        print("📥 步骤1：多源数据整合")
        print("=" * 60)

        self.integrated_data = self.data_integrator.integrate_all_data()
        if self.integrated_data is None:
            print("❌ 数据整合失败")
            return

        self.evaluation_data = self.data_integrator.evaluation_data

        # 2. 综合评估
        print("\n" + "=" * 60)
        print("📊 步骤2：综合评估分析")
        print("=" * 60)

        self.evaluation_results = self.evaluator.conduct_comprehensive_evaluation(
            self.evaluation_data
        )

        # 3. 政策仿真
        print("\n" + "=" * 60)
        print("🎮 步骤3：政策效果仿真")
        print("=" * 60)

        comprehensive_scores = self.evaluation_results.get("comprehensive_scores")
        if comprehensive_scores is not None:
            self.simulation_results = self.simulator.run_policy_simulations(
                self.evaluation_data, comprehensive_scores
            )

        # 4. 可视化
        print("\n" + "=" * 60)
        print("🎨 步骤4：结果可视化")
        print("=" * 60)

        self.create_visualizations()

        # 5. 生成报告
        print("\n" + "=" * 60)
        print("📋 步骤5：生成综合报告")
        print("=" * 60)

        self.generate_comprehensive_report()

        print("\n" + "=" * 70)
        print("🎉 实验6：综合评估与政策仿真完成！")
        print("=" * 70)

        return {
            "integrated_data": self.integrated_data,
            "evaluation_results": self.evaluation_results,
            "simulation_results": self.simulation_results
        }

    def create_visualizations(self):
        """创建可视化"""
        # 1. 综合评估可视化
        if self.evaluation_results:
            self.visualizer.plot_comprehensive_evaluation(
                self.evaluation_results,
                "粤港澳大湾区数据要素流动综合评估"
            )

        # 2. 政策仿真可视化
        if self.evaluation_results and self.simulation_results:
            comprehensive_scores = self.evaluation_results.get("comprehensive_scores")
            if comprehensive_scores is not None:
                self.visualizer.plot_policy_simulation(
                    self.simulation_results,
                    comprehensive_scores,
                    "政策效果仿真对比"
                )

        # 3. 交互式仪表板
        if self.evaluation_results and self.simulation_results:
            self.visualizer.plot_comparison_dashboard(
                self.evaluation_results,
                self.simulation_results,
                "综合评估与政策仿真仪表板"
            )

    def generate_comprehensive_report(self):
        """生成综合报告"""
        print("📋 生成综合报告...")

        report_data = {
            "实验信息": {
                "实验名称": "粤港澳大湾区数据要素流动综合评估与政策仿真",
                "完成时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "分析城市数量": len(self.integrated_data) if self.integrated_data is not None else 0,
                "评估维度": self.config.evaluation_dimensions,
                "政策情景": self.config.policy_scenarios
            },
            "综合评估结果": {},
            "政策仿真结果": {},
            "决策建议": {},
            "文件输出": {}
        }

        # 综合评估结果
        if self.evaluation_results:
            report_data["综合评估结果"] = {
                "排名结果": self.evaluation_results.get("ranking", {}).to_dict('records')
                if isinstance(self.evaluation_results.get("ranking"), pd.DataFrame) else [],
                "综合得分统计": self.get_score_statistics(self.evaluation_results.get("comprehensive_scores")),
                "优势分析": self.extract_strength_analysis(self.evaluation_results.get("classification", {})),
                "短板分析": self.extract_weakness_analysis(self.evaluation_results.get("classification", {}))
            }

        # 政策仿真结果
        if self.simulation_results:
            scenario_comparison = []
            for scenario, results in self.simulation_results.items():
                final_scores = results.get("final_scores")
                if final_scores is not None:
                    scenario_comparison.append({
                        "情景": scenario,
                        "最终平均得分": float(final_scores.mean()),
                        "总增长": float(results.get("total_growth", 0)),
                        "不平等变化": float(results.get("inequality_change", 0))
                    })

            report_data["政策仿真结果"] = {
                "情景对比": scenario_comparison,
                "最优情景": self.identify_optimal_scenario(scenario_comparison)
            }

        # 决策建议
        report_data["决策建议"] = self.generate_decision_recommendations()

        # 收集输出文件
        report_data["文件输出"] = self.collect_output_files()

        # 保存报告
        report_path = os.path.join(self.config.intermediate_dir, 'comprehensive_report.json')
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, ensure_ascii=False, indent=2)

        print(f"✅ 综合报告已保存: {report_path}")

        # 打印摘要
        self.print_report_summary(report_data)

    def get_score_statistics(self, comprehensive_scores: pd.Series) -> Dict[str, float]:
        """获取得分统计"""
        if comprehensive_scores is None:
            return {}

        return {
            "平均分": float(comprehensive_scores.mean()),
            "中位数": float(comprehensive_scores.median()),
            "最高分": float(comprehensive_scores.max()),
            "最低分": float(comprehensive_scores.min()),
            "标准差": float(comprehensive_scores.std()),
            "变异系数": float(comprehensive_scores.std() / comprehensive_scores.mean()
                              if comprehensive_scores.mean() > 0 else 0)
        }

    def extract_strength_analysis(self, classification: Dict[str, Any]) -> List[str]:
        """提取优势分析"""
        strengths = []

        if classification and "优势分析" in classification:
            advantage_analysis = classification["优势分析"]

            for dimension, data in advantage_analysis.items():
                top_cities = data.get("top_cities", [])
                if top_cities:
                    strengths.append(f"{dimension}优势城市: {', '.join(top_cities[:3])}")

        return strengths[:5]  # 返回前5个优势

    def extract_weakness_analysis(self, classification: Dict[str, Any]) -> List[str]:
        """提取短板分析"""
        weaknesses = []

        if classification and "短板分析" in classification:
            weakness_analysis = classification["短板分析"]

            for dimension, data in weakness_analysis.items():
                bottom_cities = data.get("bottom_cities", [])
                if bottom_cities:
                    weaknesses.append(f"{dimension}短板城市: {', '.join(bottom_cities[:3])}")

        return weaknesses[:5]  # 返回前5个短板

    def identify_optimal_scenario(self, scenario_comparison: List[Dict]) -> Dict[str, Any]:
        """识别最优政策情景"""
        if not scenario_comparison:
            return {"情景": "无数据", "理由": "无仿真结果"}

        # 综合考虑得分增长和不平等变化
        best_scenario = None
        best_score = -float('inf')

        for scenario in scenario_comparison:
            # 计算综合评分（增长 - 不平等恶化 × 权重）
            growth = scenario["最终平均得分"]
            inequality_change = scenario["不平等变化"]

            # 不平等恶化会被惩罚
            score = growth - abs(inequality_change) * 10

            if score > best_score:
                best_score = score
                best_scenario = scenario

        return {
            "情景": best_scenario.get("情景", "未知"),
            "最终平均得分": best_scenario.get("最终平均得分", 0),
            "总增长": best_scenario.get("总增长", 0),
            "推荐理由": self.get_scenario_recommendation(best_scenario.get("情景", ""))
        }

    def get_scenario_recommendation(self, scenario: str) -> str:
        """获取情景推荐理由"""
        recommendations = {
            "基准情景": "保持现有发展趋势",
            "创新发展": "适合技术基础好的城市，能快速提升竞争力",
            "均衡发展": "适合区域发展不平衡的地区，能缩小差距",
            "绿色发展": "适合生态环境敏感地区，实现可持续发展",
            "协同发展": "适合城市联系紧密的区域，能提升整体效率",
            "开放发展": "适合外向型经济地区，能拓展发展空间"
        }

        return recommendations.get(scenario, "需要根据具体情况选择")

    def generate_decision_recommendations(self) -> Dict[str, List[str]]:
        """生成决策建议"""
        recommendations = {
            "战略定位": [
                "将粤港澳大湾区建设成为全球数据要素流动枢纽",
                "打造具有国际竞争力的数字经济发展高地",
                "构建数据驱动的新型区域发展模式"
            ],
            "发展路径": [
                "以广州、深圳、香港为核心，辐射带动周边城市",
                "加强数字基础设施建设，提升网络支撑能力",
                "促进数据要素市场化配置，释放数据价值"
            ],
            "政策措施": [
                "制定统一的数据要素市场规则和标准体系",
                "加强数据安全和隐私保护制度建设",
                "推动跨区域数据共享和业务协同"
            ],
            "保障机制": [
                "建立跨部门协调机制，形成政策合力",
                "加大财政投入，支持数字技术创新",
                "培养数字化人才，提升全民数字素养"
            ]
        }

        return recommendations

    def collect_output_files(self) -> Dict[str, List[str]]:
        """收集输出文件"""
        files_dict = {
            "可视化文件": [],
            "数据文件": [],
            "报告文件": [],
            "仪表板文件": []
        }

        # 可视化文件
        figures_dir = Path(self.config.figures_dir)
        if figures_dir.exists():
            for file in figures_dir.glob("*.png"):
                files_dict["可视化文件"].append(file.name)

        # 数据文件
        intermediate_dir = Path(self.config.intermediate_dir)
        if intermediate_dir.exists():
            for file in intermediate_dir.glob("*.csv"):
                files_dict["数据文件"].append(file.name)
            for file in intermediate_dir.glob("*.json"):
                files_dict["报告文件"].append(file.name)

        # 仪表板文件
        dashboard_dir = Path(self.config.dashboard_dir)
        if dashboard_dir.exists():
            for file in dashboard_dir.glob("*.html"):
                files_dict["仪表板文件"].append(file.name)

        return files_dict

    def print_report_summary(self, report_data: Dict):
        """打印报告摘要"""
        print("\n📋 综合评估报告摘要:")
        print("-" * 50)

        print(f"📊 分析维度: {len(report_data['实验信息']['评估维度'])}个")
        print(f"📊 政策情景: {len(report_data['实验信息']['政策情景'])}种")

        if report_data["综合评估结果"]:
            score_stats = report_data["综合评估结果"].get("综合得分统计", {})
            if score_stats:
                print(f"\n📊 综合得分统计:")
                print(f"  平均分: {score_stats.get('平均分', 0):.1f}")
                print(f"  最高分: {score_stats.get('最高分', 0):.1f}")
                print(f"  最低分: {score_stats.get('最低分', 0):.1f}")

            strengths = report_data["综合评估结果"].get("优势分析", [])
            if strengths:
                print(f"\n📊 主要优势:")
                for strength in strengths[:3]:
                    print(f"  • {strength}")

        if report_data["政策仿真结果"]:
            optimal_scenario = report_data["政策仿真结果"].get("最优情景", {})
            if optimal_scenario:
                print(f"\n📊 推荐政策: {optimal_scenario.get('情景', '未知')}")
                print(f"  推荐理由: {optimal_scenario.get('推荐理由', '')}")

        print(f"\n📁 生成文件:")
        for category, files in report_data["文件输出"].items():
            if files:
                print(f"  {category}: {len(files)}个文件")


# ==================== 主函数 ====================
def run_experiment6():
    """运行实验6：综合评估与政策仿真"""

    # 初始化配置
    config = ComprehensiveExperimentConfig()

    # 创建管理器并运行评估
    manager = ComprehensiveAssessmentManager(config)
    results = manager.run_comprehensive_assessment()

    print("\n" + "=" * 70)
    print("🎯 实验6完成总结:")
    print("=" * 70)
    print("✅ 已完成的分析:")
    print("  1. 多源数据整合与指标体系构建")
    print("  2. 多维综合评估（6大维度，多种权重方法）")
    print("  3. 城市分类与优劣势分析")
    print("  4. 空间格局与热点分析")
    print("  5. 多情景政策效果仿真（6种发展情景）")
    print("  6. 决策支持系统与可视化仪表板")
    print("\n📁 输出文件位于:")
    print(f"  可视化: {config.figures_dir}")
    print(f"  数据文件: {config.intermediate_dir}")
    print(f"  仪表板: {config.dashboard_dir}")
    print(f"  政策仿真: {config.policy_dir}")
    print("\n💡 应用价值:")
    print("  - 为粤港澳大湾区数据要素流动提供全面评估")
    print("  - 支持多情景政策模拟与效果预测")
    print("  - 为区域数字经济发展提供决策支持")
    print("  - 推动数据要素市场化配置改革")
    print("=" * 70)

    return results


# ==================== 执行实验 ====================
if __name__ == "__main__":
    try:
        # 确保中文字体设置
        import matplotlib

        matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        matplotlib.rcParams['axes.unicode_minus'] = False

        results = run_experiment6()
    except Exception as e:
        print(f"❌ 实验6执行失败: {e}")
        import traceback

        traceback.print_exc()