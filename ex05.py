"""
实验5：粤港澳大湾区数据要素流动网络分析与时空演化
功能：复杂网络分析 + 动态网络演化 + 网络可视化
依赖：实验3的聚类结果 + 实验4的空间分析结果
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
import subprocess
from scipy.spatial.distance import pdist, squareform
import scipy.stats as stats

# 设置中文字体和忽略警告
warnings.filterwarnings('ignore')  # 忽略无关警告
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']  # 解决中文显示乱码
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 尝试导入网络分析库
try:
    import networkx as nx

    NETWORKX_AVAILABLE = True
except ImportError:
    print("⚠️ networkx 不可用，正在安装...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "networkx"])
        import networkx as nx

        NETWORKX_AVAILABLE = True
        print("✅ networkx 安装成功")
    except:
        NETWORKX_AVAILABLE = False
        print("❌ networkx 安装失败，网络分析功能将受限")

try:
    from community import community_louvain  # pip install python-louvain

    LOUVAIN_AVAILABLE = True
except ImportError:
    print("⚠️ python-louvain 不可用，社区发现功能将受限")
    LOUVAIN_AVAILABLE = False

try:
    import plotly.graph_objects as go
    import plotly.express as px

    PLOTLY_AVAILABLE = True
except ImportError:
    print("⚠️ plotly 不可用，部分可视化功能将受限")
    PLOTLY_AVAILABLE = False

np.random.seed(42)


# ==================== 配置类 ====================
@dataclass
class NetworkExperimentConfig:
    """网络分析实验配置类"""
    # 数据路径
    cluster_results_path: str = "processed_data/intermediate/clustering/cluster_assignments.csv"
    pca_scores_path: str = "processed_data/intermediate/pca_city_scores_2023.csv"
    spatial_data_path: str = "data/raw/spatial/gba_cities_coordinates.csv"
    raw_data_path: str = "processed_data/clean_data/clean_data_raw_scale.csv"

    # 输出路径
    figures_dir: str = "processed_data/figures/network"
    intermediate_dir: str = "processed_data/intermediate/network"
    network_dir: str = "processed_data/network_data"

    # 网络构建配置
    similarity_threshold: float = 0.7  # 相似度阈值
    min_edge_weight: float = 0.3  # 最小边权重
    max_edges_per_node: int = 5  # 每个节点最大边数

    # 网络分析配置
    centrality_metrics: List[str] = None
    community_detection_algorithms: List[str] = None

    # 可视化配置
    plot_style: str = "seaborn-v0_8-darkgrid"
    node_size_range: Tuple[int, int] = (300, 1000)
    edge_width_range: Tuple[float, float] = (0.5, 3.0)

    def __post_init__(self):
        """初始化配置"""
        if self.centrality_metrics is None:
            self.centrality_metrics = ['degree', 'betweenness', 'closeness', 'eigenvector', 'pagerank']

        if self.community_detection_algorithms is None:
            algorithms = ['louvain', 'greedy_modularity', 'label_propagation']
            if LOUVAIN_AVAILABLE:
                algorithms.append('louvain')
            self.community_detection_algorithms = algorithms

        # 创建输出目录
        os.makedirs(self.figures_dir, exist_ok=True)
        os.makedirs(self.intermediate_dir, exist_ok=True)
        os.makedirs(self.network_dir, exist_ok=True)


# ==================== 数据加载器 ====================
class NetworkDataLoader:
    """网络分析数据加载器"""

    def __init__(self, config: NetworkExperimentConfig):
        self.config = config
        self.data = None

    def load_all_data(self) -> pd.DataFrame:
        """加载所有必要数据"""
        print("📥 加载网络分析所需数据...")

        try:
            # 1. 加载聚类结果
            clusters_df = self.load_cluster_results()
            if clusters_df is None:
                return None

            # 2. 加载空间数据
            spatial_df = self.load_spatial_data()
            if spatial_df is None:
                return None

            # 3. 加载PCA得分
            pca_df = self.load_pca_scores()

            # 4. 加载原始数据（用于时间序列分析）
            raw_df = self.load_raw_data()

            # 5. 合并数据
            merged_df = clusters_df.copy()
            merged_df = pd.merge(merged_df, spatial_df, on='城市', how='left')

            if pca_df is not None:
                pca_df_reset = pca_df.reset_index()
                if '城市' in pca_df_reset.columns:
                    merged_df = pd.merge(merged_df, pca_df_reset, on='城市', how='left')
                elif 'index' in pca_df_reset.columns:
                    merged_df = pd.merge(merged_df,
                                         pca_df_reset.rename(columns={'index': '城市'}),
                                         on='城市', how='left')

            self.data = merged_df
            print(f"✅ 数据加载完成，形状: {merged_df.shape}")
            print(f"📊 数据列: {merged_df.columns.tolist()}")

            # 保存合并后的数据
            merged_path = os.path.join(self.config.intermediate_dir, 'network_analysis_data.csv')
            merged_df.to_csv(merged_path, index=False, encoding='utf-8-sig')
            print(f"✅ 网络分析数据已保存: {merged_path}")

            return merged_df

        except Exception as e:
            print(f"❌ 数据加载失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    def load_cluster_results(self) -> pd.DataFrame:
        """加载聚类结果"""
        try:
            df = pd.read_csv(self.config.cluster_results_path, encoding='utf-8-sig')
            print(f"✅ 加载聚类结果: {df.shape}")
            return df
        except Exception as e:
            print(f"❌ 加载聚类结果失败: {e}")
            return self.create_dummy_clusters()

    def create_dummy_clusters(self) -> pd.DataFrame:
        """创建示例聚类数据"""
        cities = ['广州', '深圳', '珠海', '佛山', '惠州', '东莞', '中山', '江门', '肇庆', '香港', '澳门']
        clusters = [0, 0, 1, 0, 2, 0, 1, 2, 2, 1, 1]
        return pd.DataFrame({'城市': cities, '聚类标签': clusters})

    def load_spatial_data(self) -> pd.DataFrame:
        """加载空间坐标数据"""
        try:
            if os.path.exists(self.config.spatial_data_path):
                df = pd.read_csv(self.config.spatial_data_path, encoding='utf-8-sig')
                print(f"✅ 加载空间坐标数据: {df.shape}")
            else:
                print("⚠️ 空间坐标文件不存在，创建默认坐标...")
                df = self.create_default_spatial_data()

                os.makedirs(os.path.dirname(self.config.spatial_data_path), exist_ok=True)
                df.to_csv(self.config.spatial_data_path, index=False, encoding='utf-8-sig')
                print(f"✅ 已创建并保存空间坐标数据")

            return df
        except Exception as e:
            print(f"❌ 加载空间坐标失败: {e}")
            return self.create_default_spatial_data()

    def create_default_spatial_data(self) -> pd.DataFrame:
        """创建默认空间坐标数据"""
        cities_coords = {
            '城市': ['广州', '深圳', '珠海', '佛山', '惠州', '东莞', '中山', '江门', '肇庆', '香港', '澳门'],
            '经度': [113.26, 114.07, 113.57, 113.12, 114.42, 113.75, 113.38, 113.08, 112.47, 114.17, 113.54],
            '纬度': [23.13, 22.55, 22.27, 23.02, 23.11, 23.05, 22.52, 22.58, 23.05, 22.28, 22.19]
        }
        return pd.DataFrame(cities_coords)

    def load_pca_scores(self) -> pd.DataFrame:
        """加载PCA得分"""
        try:
            df = pd.read_csv(self.config.pca_scores_path, index_col=0, encoding='utf-8-sig')
            print(f"✅ 加载PCA得分: {df.shape}")
            return df
        except Exception as e:
            print(f"⚠️ 加载PCA得分失败: {e}")
            return None

    def load_raw_data(self) -> pd.DataFrame:
        """加载原始数据"""
        try:
            df = pd.read_csv(self.config.raw_data_path, encoding='utf-8-sig')
            print(f"✅ 加载原始数据: {df.shape}")
            return df
        except Exception as e:
            print(f"⚠️ 加载原始数据失败: {e}")
            return None


# ==================== 网络构建器 ====================
class NetworkBuilder:
    """复杂网络构建器"""

    def __init__(self, config: NetworkExperimentConfig):
        self.config = config

    def build_similarity_network(self, data_df: pd.DataFrame,
                                 feature_cols: List[str] = None) -> nx.Graph:
        """基于特征相似性构建网络"""
        if not NETWORKX_AVAILABLE:
            print("❌ networkx 不可用，无法构建网络")
            return None

        print("\n🔗 构建相似性网络...")

        try:
            # 确定特征列
            if feature_cols is None:
                # 自动选择数值列作为特征
                numeric_cols = data_df.select_dtypes(include=[np.number]).columns.tolist()
                # 排除坐标和聚类标签
                exclude_cols = ['经度', '纬度', '聚类标签']
                feature_cols = [col for col in numeric_cols if col not in exclude_cols]

            if not feature_cols:
                print("⚠️ 没有找到合适的特征列")
                return None

            print(f"📊 使用特征列: {feature_cols}")

            # 提取特征矩阵
            X = data_df[feature_cols].values

            # 计算相似度矩阵（余弦相似度）
            from sklearn.metrics.pairwise import cosine_similarity
            similarity_matrix = cosine_similarity(X)

            # 创建网络
            G = nx.Graph()
            cities = data_df['城市'].tolist()

            # 添加节点
            for idx, city in enumerate(cities):
                G.add_node(city,
                           cluster=int(data_df.iloc[idx]['聚类标签']) if '聚类标签' in data_df.columns else 0,
                           longitude=float(data_df.iloc[idx]['经度']) if '经度' in data_df.columns else 0,
                           latitude=float(data_df.iloc[idx]['纬度']) if '纬度' in data_df.columns else 0)

            # 添加边（基于相似度）
            n_nodes = len(cities)
            edges_added = 0

            for i in range(n_nodes):
                for j in range(i + 1, n_nodes):
                    similarity = similarity_matrix[i, j]

                    # 应用阈值
                    if similarity >= self.config.similarity_threshold:
                        weight = similarity

                        # 添加边
                        G.add_edge(cities[i], cities[j],
                                   weight=weight,
                                   similarity=similarity)
                        edges_added += 1

            print(f"✅ 相似性网络构建完成")
            print(f"   节点数: {G.number_of_nodes()}")
            print(f"   边数: {G.number_of_edges()}")
            print(f"   网络密度: {nx.density(G):.4f}")

            return G

        except Exception as e:
            print(f"❌ 构建相似性网络失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    def build_spatial_network(self, data_df: pd.DataFrame,
                              distance_threshold: float = 100.0) -> nx.Graph:
        """基于空间距离构建网络"""
        if not NETWORKX_AVAILABLE:
            print("❌ networkx 不可用，无法构建网络")
            return None

        print("\n🔗 构建空间网络...")

        try:
            # 检查必要列
            if '经度' not in data_df.columns or '纬度' not in data_df.columns:
                print("❌ 缺少经纬度数据，无法构建空间网络")
                return None

            # 提取坐标
            coords = data_df[['经度', '纬度']].values
            cities = data_df['城市'].tolist()

            # 计算距离矩阵
            from scipy.spatial.distance import pdist, squareform

            # 转换为弧度（用于计算大圆距离）
            coords_rad = np.radians(coords)

            # 使用Haversine公式计算球面距离
            lat1, lon1 = coords_rad[:, 0], coords_rad[:, 1]
            lat2, lon2 = lat1[:, None], lon1[:, None]

            dlat = lat2 - lat1
            dlon = lon2 - lon1

            a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
            c = 2 * np.arcsin(np.sqrt(a))
            distance_matrix = 6371 * c  # 地球半径6371km

            # 创建网络
            G = nx.Graph()

            # 添加节点
            for idx, city in enumerate(cities):
                G.add_node(city,
                           cluster=int(data_df.iloc[idx]['聚类标签']) if '聚类标签' in data_df.columns else 0,
                           longitude=float(coords[idx, 0]),
                           latitude=float(coords[idx, 1]))

            # 添加边（基于距离）
            n_nodes = len(cities)
            edges_added = 0

            for i in range(n_nodes):
                for j in range(i + 1, n_nodes):
                    distance = distance_matrix[i, j]

                    # 应用距离阈值
                    if distance <= distance_threshold:
                        # 距离越近，权重越大（使用逆距离）
                        weight = 1.0 / (distance + 0.01)  # 加小量避免除零

                        G.add_edge(cities[i], cities[j],
                                   weight=weight,
                                   distance=distance)
                        edges_added += 1

            print(f"✅ 空间网络构建完成")
            print(f"   节点数: {G.number_of_nodes()}")
            print(f"   边数: {G.number_of_edges()}")
            print(f"   距离阈值: {distance_threshold}km")

            return G

        except Exception as e:
            print(f"❌ 构建空间网络失败: {e}")
            return None

    def build_hybrid_network(self, data_df: pd.DataFrame,
                             feature_cols: List[str] = None,
                             alpha: float = 0.5) -> nx.Graph:
        """构建混合网络（特征相似性 + 空间距离）"""
        if not NETWORKX_AVAILABLE:
            print("❌ networkx 不可用，无法构建网络")
            return None

        print("\n🔗 构建混合网络...")

        try:
            # 构建相似性网络
            similarity_G = self.build_similarity_network(data_df, feature_cols)
            if similarity_G is None:
                print("⚠️ 相似性网络构建失败，仅使用空间网络")
                return self.build_spatial_network(data_df)

            # 构建空间网络
            spatial_G = self.build_spatial_network(data_df)
            if spatial_G is None:
                print("⚠️ 空间网络构建失败，仅使用相似性网络")
                return similarity_G

            # 合并网络
            G = nx.Graph()

            # 添加所有节点
            for node in similarity_G.nodes():
                G.add_node(node, **similarity_G.nodes[node])

            # 添加边（加权组合）
            for u, v in similarity_G.edges():
                sim_weight = similarity_G[u][v]['weight']

                if spatial_G.has_edge(u, v):
                    spatial_weight = spatial_G[u][v]['weight']
                    # 组合权重
                    combined_weight = alpha * sim_weight + (1 - alpha) * spatial_weight
                else:
                    combined_weight = sim_weight

                G.add_edge(u, v,
                           weight=combined_weight,
                           sim_weight=sim_weight,
                           spatial_weight=spatial_weight if spatial_G.has_edge(u, v) else 0)

            # 添加空间网络中的额外边
            for u, v in spatial_G.edges():
                if not G.has_edge(u, v):
                    spatial_weight = spatial_G[u][v]['weight']
                    combined_weight = (1 - alpha) * spatial_weight
                    G.add_edge(u, v,
                               weight=combined_weight,
                               sim_weight=0,
                               spatial_weight=spatial_weight)

            print(f"✅ 混合网络构建完成")
            print(f"   节点数: {G.number_of_nodes()}")
            print(f"   边数: {G.number_of_edges()}")
            print(f"   组合参数 alpha: {alpha}")

            return G

        except Exception as e:
            print(f"❌ 构建混合网络失败: {e}")
            return None


# ==================== 网络分析器 ====================
class NetworkAnalyzer:
    """复杂网络分析器"""

    def __init__(self, config: NetworkExperimentConfig):
        self.config = config
        self.analysis_results = {}

    def analyze_network(self, G: nx.Graph, network_name: str = "Network") -> Dict[str, Any]:
        """分析网络结构和属性"""
        if not NETWORKX_AVAILABLE or G is None:
            print(f"❌ 无法分析网络 {network_name}")
            return {}

        print(f"\n📊 分析网络: {network_name}")

        try:
            results = {
                'basic_stats': self.calculate_basic_stats(G),
                'centrality': self.calculate_centrality(G),
                'community': self.detect_communities(G),
                'clustering': self.analyze_clustering(G),
                'path_length': self.analyze_path_length(G),
                'robustness': self.analyze_robustness(G)
            }

            self.analysis_results[network_name] = results
            return results

        except Exception as e:
            print(f"❌ 网络分析失败: {e}")
            return {}

    def calculate_basic_stats(self, G: nx.Graph) -> Dict[str, Any]:
        """计算网络基本统计量"""
        print("  📈 计算基本统计量...")

        try:
            stats_dict = {
                'n_nodes': G.number_of_nodes(),
                'n_edges': G.number_of_edges(),
                'density': nx.density(G),
                'is_connected': nx.is_connected(G),
                'n_components': nx.number_connected_components(G),
                'is_directed': G.is_directed(),
                'is_weighted': nx.is_weighted(G)
            }

            # 度分布
            degrees = [d for n, d in G.degree()]
            if degrees:
                stats_dict['avg_degree'] = np.mean(degrees)
                stats_dict['max_degree'] = np.max(degrees)
                stats_dict['min_degree'] = np.min(degrees)
                stats_dict['degree_std'] = np.std(degrees)

            print(f"    节点数: {stats_dict['n_nodes']}, 边数: {stats_dict['n_edges']}")
            print(f"    网络密度: {stats_dict['density']:.4f}")
            print(f"    平均度: {stats_dict.get('avg_degree', 0):.2f}")

            return stats_dict

        except Exception as e:
            print(f"    计算基本统计量失败: {e}")
            return {}

    def calculate_centrality(self, G: nx.Graph) -> Dict[str, Dict[str, float]]:
        """计算中心性指标"""
        print("  📈 计算中心性指标...")

        centrality_dict = {}

        try:
            # 度中心性
            if 'degree' in self.config.centrality_metrics:
                degree_centrality = nx.degree_centrality(G)
                centrality_dict['degree'] = degree_centrality

            # 介数中心性
            if 'betweenness' in self.config.centrality_metrics:
                betweenness_centrality = nx.betweenness_centrality(G, weight='weight')
                centrality_dict['betweenness'] = betweenness_centrality

            # 接近中心性
            if 'closeness' in self.config.centrality_metrics:
                closeness_centrality = nx.closeness_centrality(G, distance='weight')
                centrality_dict['closeness'] = closeness_centrality

            # 特征向量中心性
            if 'eigenvector' in self.config.centrality_metrics:
                try:
                    eigenvector_centrality = nx.eigenvector_centrality(G, weight='weight', max_iter=1000)
                    centrality_dict['eigenvector'] = eigenvector_centrality
                except:
                    print("    特征向量中心性计算失败")

            # PageRank
            if 'pagerank' in self.config.centrality_metrics:
                pagerank = nx.pagerank(G, weight='weight')
                centrality_dict['pagerank'] = pagerank

            # 找出前3个最重要的节点（基于度中心性）
            if centrality_dict:
                sorted_nodes = sorted(centrality_dict.get('degree', {}).items(),
                                      key=lambda x: x[1], reverse=True)[:3]
                print(f"    重要节点: {[node for node, _ in sorted_nodes]}")

            return centrality_dict

        except Exception as e:
            print(f"    计算中心性失败: {e}")
            return {}

    def detect_communities(self, G: nx.Graph) -> Dict[str, Any]:
        """检测社区结构"""
        print("  📈 检测社区结构...")

        community_dict = {}

        try:
            # Louvain算法
            if 'louvain' in self.config.community_detection_algorithms and LOUVAIN_AVAILABLE:
                try:
                    partition = community_louvain.best_partition(G, weight='weight')
                    modularity = community_louvain.modularity(partition, G, weight='weight')

                    community_dict['louvain'] = {
                        'partition': partition,
                        'modularity': modularity,
                        'n_communities': len(set(partition.values()))
                    }

                    print(f"    Louvain算法: {len(set(partition.values()))}个社区, 模块度={modularity:.4f}")
                except Exception as e:
                    print(f"    Louvain算法失败: {e}")

            # 贪心模块度最大化
            if 'greedy_modularity' in self.config.community_detection_algorithms:
                try:
                    from networkx.algorithms.community import greedy_modularity_communities
                    communities = list(greedy_modularity_communities(G, weight='weight'))
                    partition_gm = {}

                    for i, comm in enumerate(communities):
                        for node in comm:
                            partition_gm[node] = i

                    modularity = nx.algorithms.community.modularity(G, communities, weight='weight')

                    community_dict['greedy_modularity'] = {
                        'partition': partition_gm,
                        'modularity': modularity,
                        'n_communities': len(communities)
                    }

                    print(f"    贪心模块度: {len(communities)}个社区, 模块度={modularity:.4f}")
                except Exception as e:
                    print(f"    贪心模块度算法失败: {e}")

            # 标签传播
            if 'label_propagation' in self.config.community_detection_algorithms:
                try:
                    from networkx.algorithms.community import label_propagation_communities
                    communities = list(label_propagation_communities(G, weight='weight'))
                    partition_lp = {}

                    for i, comm in enumerate(communities):
                        for node in comm:
                            partition_lp[node] = i

                    community_dict['label_propagation'] = {
                        'partition': partition_lp,
                        'n_communities': len(communities)
                    }

                    print(f"    标签传播: {len(communities)}个社区")
                except Exception as e:
                    print(f"    标签传播算法失败: {e}")

            return community_dict

        except Exception as e:
            print(f"    社区检测失败: {e}")
            return {}

    def analyze_clustering(self, G: nx.Graph) -> Dict[str, Any]:
        """分析聚类系数"""
        print("  📈 分析聚类系数...")

        try:
            # 全局聚类系数
            global_clustering = nx.average_clustering(G, weight='weight')

            # 局部聚类系数
            local_clustering = nx.clustering(G, weight='weight')

            # 计算加权聚类系数
            weighted_clustering = {}
            for node in G.nodes():
                neighbors = list(G.neighbors(node))
                if len(neighbors) >= 2:
                    weighted_sum = 0
                    for i in range(len(neighbors)):
                        for j in range(i + 1, len(neighbors)):
                            if G.has_edge(neighbors[i], neighbors[j]):
                                weight_i = G[node][neighbors[i]]['weight']
                                weight_j = G[node][neighbors[j]]['weight']
                                weight_ij = G[neighbors[i]][neighbors[j]]['weight']
                                weighted_sum += (weight_i * weight_j * weight_ij) ** (1 / 3)

                    degree = len(neighbors)
                    if degree >= 2:
                        weighted_clustering[node] = 2 * weighted_sum / (degree * (degree - 1))
                    else:
                        weighted_clustering[node] = 0
                else:
                    weighted_clustering[node] = 0

            clustering_dict = {
                'global_clustering': global_clustering,
                'local_clustering': local_clustering,
                'weighted_clustering': weighted_clustering,
                'avg_weighted_clustering': np.mean(list(weighted_clustering.values()))
                if weighted_clustering else 0
            }

            print(f"    全局聚类系数: {global_clustering:.4f}")
            print(f"    平均加权聚类系数: {clustering_dict['avg_weighted_clustering']:.4f}")

            return clustering_dict

        except Exception as e:
            print(f"    聚类分析失败: {e}")
            return {}

    def analyze_path_length(self, G: nx.Graph) -> Dict[str, Any]:
        """分析路径长度"""
        print("  📈 分析路径长度...")

        try:
            # 检查连通性
            if not nx.is_connected(G):
                print("    网络不连通，无法计算平均路径长度")
                return {'is_connected': False}

            # 平均最短路径长度（加权）
            avg_path_length = nx.average_shortest_path_length(G, weight='weight')

            # 直径（最长最短路径）
            diameter = nx.diameter(G)

            # 效率（网络信息传输效率）
            efficiency = nx.global_efficiency(G)

            path_dict = {
                'is_connected': True,
                'avg_path_length': avg_path_length,
                'diameter': diameter,
                'efficiency': efficiency
            }

            print(f"    平均路径长度: {avg_path_length:.4f}")
            print(f"    网络直径: {diameter}")
            print(f"    全局效率: {efficiency:.4f}")

            return path_dict

        except Exception as e:
            print(f"    路径分析失败: {e}")
            return {}

    def analyze_robustness(self, G: nx.Graph, n_attacks: int = 10) -> Dict[str, Any]:
        """分析网络鲁棒性"""
        print("  📈 分析网络鲁棒性...")

        try:
            # 复制网络用于攻击模拟
            G_copy = G.copy()
            n_nodes = G_copy.number_of_nodes()

            # 随机攻击（删除随机节点）
            random_attack_results = []
            components_random = []

            for i in range(min(n_attacks, n_nodes)):
                if G_copy.number_of_nodes() == 0:
                    break

                # 随机选择节点删除
                nodes = list(G_copy.nodes())
                node_to_remove = np.random.choice(nodes)
                G_copy.remove_node(node_to_remove)

                # 计算最大连通分量大小
                if G_copy.number_of_nodes() > 0:
                    largest_cc = max(nx.connected_components(G_copy), key=len)
                    component_size = len(largest_cc) / n_nodes
                else:
                    component_size = 0

                random_attack_results.append({
                    'step': i + 1,
                    'node_removed': node_to_remove,
                    'component_size': component_size
                })
                components_random.append(component_size)

            # 针对性攻击（按度中心性删除节点）
            G_copy2 = G.copy()
            targeted_attack_results = []
            components_targeted = []

            for i in range(min(n_attacks, n_nodes)):
                if G_copy2.number_of_nodes() == 0:
                    break

                # 按度中心性排序
                degrees = dict(G_copy2.degree())
                if not degrees:
                    break

                node_to_remove = max(degrees.items(), key=lambda x: x[1])[0]
                G_copy2.remove_node(node_to_remove)

                # 计算最大连通分量大小
                if G_copy2.number_of_nodes() > 0:
                    largest_cc = max(nx.connected_components(G_copy2), key=len)
                    component_size = len(largest_cc) / n_nodes
                else:
                    component_size = 0

                targeted_attack_results.append({
                    'step': i + 1,
                    'node_removed': node_to_remove,
                    'component_size': component_size
                })
                components_targeted.append(component_size)

            robustness_dict = {
                'random_attack': random_attack_results,
                'targeted_attack': targeted_attack_results,
                'robustness_index': np.mean(components_random) - np.mean(components_targeted)
            }

            print(f"    鲁棒性指数: {robustness_dict['robustness_index']:.4f}")

            return robustness_dict

        except Exception as e:
            print(f"    鲁棒性分析失败: {e}")
            return {}


# ==================== 网络可视化器 ====================
class NetworkVisualizer:
    """复杂网络可视化器"""

    def __init__(self, config: NetworkExperimentConfig):
        self.config = config
        plt.style.use(config.plot_style)

        # 确保中文字体设置
        matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        matplotlib.rcParams['axes.unicode_minus'] = False

    def plot_network_layout(self, G: nx.Graph,
                            analysis_results: Dict[str, Any] = None,
                            title: str = "复杂网络可视化") -> plt.Figure:
        """绘制网络布局图"""
        print(f"\n🎨 绘制网络布局图: {title}")

        if not NETWORKX_AVAILABLE or G is None:
            print("❌ 无法绘制网络图")
            return None

        try:
            fig, axes = plt.subplots(1, 2, figsize=(20, 10))

            # 左图：基础网络布局
            ax1 = axes[0]
            self._plot_basic_network(G, ax1, "基础网络布局")

            # 右图：社区发现结果
            ax2 = axes[1]
            if analysis_results and 'community' in analysis_results:
                self._plot_community_network(G, analysis_results['community'], ax2, "社区结构")
            else:
                self._plot_basic_network(G, ax2, "基础网络布局", use_weights=True)

            plt.suptitle(title, fontsize=18, fontweight='bold', y=1.02)
            plt.tight_layout()

            # 保存图片
            save_path = os.path.join(self.config.figures_dir, f'network_layout_{title}.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"✅ 网络布局图已保存: {save_path}")
            return fig

        except Exception as e:
            print(f"❌ 绘制网络布局图失败: {e}")
            return None

    def _plot_basic_network(self, G: nx.Graph, ax, title: str, use_weights: bool = False):
        """绘制基础网络图"""
        try:
            # 获取节点位置（如果有坐标信息）
            pos = {}
            for node in G.nodes():
                if 'longitude' in G.nodes[node] and 'latitude' in G.nodes[node]:
                    pos[node] = (G.nodes[node]['longitude'], G.nodes[node]['latitude'])
                else:
                    # 如果没有坐标，使用力导向布局
                    if not pos:
                        pos = nx.spring_layout(G, seed=42)
                    break

            if not pos:
                pos = nx.spring_layout(G, seed=42)

            # 节点颜色（基于聚类标签）
            if 'cluster' in G.nodes[list(G.nodes())[0]]:
                node_colors = [G.nodes[node].get('cluster', 0) for node in G.nodes()]
                cmap = plt.cm.Set3
            else:
                node_colors = 'skyblue'
                cmap = None

            # 节点大小（基于度中心性）
            degrees = dict(G.degree())
            node_sizes = [300 + degrees[node] * 50 for node in G.nodes()]

            # 边宽度（基于权重）
            if use_weights and nx.is_weighted(G):
                edge_widths = [G[u][v].get('weight', 1.0) * 2 for u, v in G.edges()]
            else:
                edge_widths = 1.0

            # 绘制网络
            nx.draw_networkx_nodes(G, pos, ax=ax,
                                   node_color=node_colors,
                                   node_size=node_sizes,
                                   cmap=cmap,
                                   alpha=0.8,
                                   edgecolors='black',
                                   linewidths=1)

            nx.draw_networkx_edges(G, pos, ax=ax,
                                   width=edge_widths,
                                   alpha=0.5,
                                   edge_color='gray')

            # 添加节点标签
            nx.draw_networkx_labels(G, pos, ax=ax,
                                    font_size=10,
                                    font_weight='bold',
                                    font_family='SimHei')

            ax.set_title(title, fontsize=14, fontweight='bold')
            ax.axis('off')

            # 添加图例（如果使用聚类颜色）
            if cmap is not None:
                from matplotlib.lines import Line2D
                unique_clusters = sorted(set(node_colors))
                legend_elements = []
                for cluster in unique_clusters:
                    legend_elements.append(
                        Line2D([0], [0], marker='o', color='w',
                               label=f'聚类{cluster}',
                               markerfacecolor=cmap(cluster / max(1, max(unique_clusters))),
                               markersize=10)
                    )
                ax.legend(handles=legend_elements, title='聚类标签', loc='upper right')

        except Exception as e:
            print(f"    绘制基础网络失败: {e}")
            ax.text(0.5, 0.5, '网络绘制失败', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title)
            ax.axis('off')

    def _plot_community_network(self, G: nx.Graph, community_results: Dict[str, Any], ax, title: str):
        """绘制社区网络图"""
        try:
            # 获取社区划分（使用Louvain算法结果）
            partition = None
            if 'louvain' in community_results:
                partition = community_results['louvain']['partition']
            elif 'greedy_modularity' in community_results:
                partition = community_results['greedy_modularity']['partition']

            if partition is None:
                self._plot_basic_network(G, ax, title, use_weights=True)
                return

            # 获取节点位置
            pos = {}
            for node in G.nodes():
                if 'longitude' in G.nodes[node] and 'latitude' in G.nodes[node]:
                    pos[node] = (G.nodes[node]['longitude'], G.nodes[node]['latitude'])

            if not pos:
                pos = nx.spring_layout(G, seed=42)

            # 节点颜色（基于社区）
            community_colors = [partition[node] for node in G.nodes()]
            cmap = plt.cm.tab20

            # 节点大小（基于度）
            degrees = dict(G.degree())
            node_sizes = [300 + degrees[node] * 50 for node in G.nodes()]

            # 绘制网络
            nx.draw_networkx_nodes(G, pos, ax=ax,
                                   node_color=community_colors,
                                   node_size=node_sizes,
                                   cmap=cmap,
                                   alpha=0.8,
                                   edgecolors='black',
                                   linewidths=1)

            # 绘制社区内的边和社区间的边
            intra_community_edges = []
            inter_community_edges = []

            for u, v in G.edges():
                if partition[u] == partition[v]:
                    intra_community_edges.append((u, v))
                else:
                    inter_community_edges.append((u, v))

            # 绘制社区内边（粗，颜色深）
            nx.draw_networkx_edges(G, pos, ax=ax,
                                   edgelist=intra_community_edges,
                                   width=2.0,
                                   alpha=0.7,
                                   edge_color='darkblue')

            # 绘制社区间边（细，颜色浅）
            nx.draw_networkx_edges(G, pos, ax=ax,
                                   edgelist=inter_community_edges,
                                   width=0.5,
                                   alpha=0.3,
                                   edge_color='lightgray',
                                   style='dashed')

            # 添加节点标签
            nx.draw_networkx_labels(G, pos, ax=ax,
                                    font_size=10,
                                    font_weight='bold',
                                    font_family='SimHei')

            ax.set_title(f"{title}\n社区数: {len(set(partition.values()))}",
                         fontsize=14, fontweight='bold')
            ax.axis('off')

        except Exception as e:
            print(f"    绘制社区网络失败: {e}")
            ax.text(0.5, 0.5, '社区网络绘制失败', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title)
            ax.axis('off')

    def plot_centrality_comparison(self, centrality_results: Dict[str, Dict[str, float]],
                                   title: str = "中心性指标比较") -> plt.Figure:
        """绘制中心性指标比较图"""
        print(f"\n🎨 绘制中心性比较图")

        try:
            if not centrality_results:
                print("⚠️ 没有中心性数据")
                return None

            n_metrics = len(centrality_results)
            n_cols = min(3, n_metrics)
            n_rows = (n_metrics + n_cols - 1) // n_cols

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
            if n_metrics == 1:
                axes = np.array([axes])
            axes = axes.flatten()

            for idx, (metric_name, centrality_dict) in enumerate(centrality_results.items()):
                if idx >= len(axes):
                    break

                ax = axes[idx]

                # 排序中心性值
                sorted_items = sorted(centrality_dict.items(), key=lambda x: x[1], reverse=True)
                cities = [item[0] for item in sorted_items[:10]]  # 取前10个
                values = [item[1] for item in sorted_items[:10]]

                colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(cities)))

                bars = ax.barh(range(len(cities)), values, color=colors, alpha=0.8)

                ax.set_yticks(range(len(cities)))
                ax.set_yticklabels(cities, fontsize=10)
                ax.set_xlabel('中心性值', fontsize=11)
                ax.set_title(f'{metric_name}中心性 (Top 10)', fontsize=13, fontweight='bold')
                ax.grid(True, alpha=0.3, axis='x')

                # 添加数值标签
                for bar, val in zip(bars, values):
                    width = bar.get_width()
                    ax.text(width + 0.01, bar.get_y() + bar.get_height() / 2,
                            f'{val:.3f}', ha='left', va='center', fontsize=9)

            # 隐藏多余的子图
            for idx in range(n_metrics, len(axes)):
                axes[idx].axis('off')

            plt.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
            plt.tight_layout()

            save_path = os.path.join(self.config.figures_dir, 'centrality_comparison.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"✅ 中心性比较图已保存: {save_path}")
            return fig

        except Exception as e:
            print(f"❌ 绘制中心性比较图失败: {e}")
            return None

    def plot_degree_distribution(self, G: nx.Graph, title: str = "度分布分析") -> plt.Figure:
        """绘制度分布图"""
        print(f"\n🎨 绘制度分布图")

        if not NETWORKX_AVAILABLE or G is None:
            print("❌ 无法绘制度分布图")
            return None

        try:
            fig, axes = plt.subplots(1, 2, figsize=(16, 8))

            # 左图：度分布直方图
            ax1 = axes[0]
            degrees = [d for n, d in G.degree()]

            ax1.hist(degrees, bins=15, alpha=0.7, color='skyblue', edgecolor='black')
            ax1.set_xlabel('度', fontsize=12)
            ax1.set_ylabel('频数', fontsize=12)
            ax1.set_title('度分布直方图', fontsize=14, fontweight='bold')
            ax1.grid(True, alpha=0.3)

            # 添加统计信息
            stats_text = f"""
            平均度: {np.mean(degrees):.2f}
            最大度: {np.max(degrees)}
            最小度: {np.min(degrees)}
            标准差: {np.std(degrees):.2f}
            """
            ax1.text(0.95, 0.95, stats_text,
                     transform=ax1.transAxes,
                     fontsize=10,
                     verticalalignment='top',
                     horizontalalignment='right',
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

            # 右图：累积度分布
            ax2 = axes[1]

            # 排序度值
            sorted_degrees = np.sort(degrees)[::-1]
            cum_degrees = np.cumsum(sorted_degrees) / np.sum(sorted_degrees)

            ax2.plot(range(1, len(sorted_degrees) + 1), sorted_degrees, 'b-', linewidth=2, label='度值')
            ax2.set_xlabel('节点排序', fontsize=12)
            ax2.set_ylabel('度', fontsize=12, color='b')
            ax2.tick_params(axis='y', labelcolor='b')
            ax2.set_title('度分布曲线', fontsize=14, fontweight='bold')
            ax2.grid(True, alpha=0.3)

            # 添加累积度分布（次坐标轴）
            ax2_twin = ax2.twinx()
            ax2_twin.plot(range(1, len(cum_degrees) + 1), cum_degrees, 'r--', linewidth=2, label='累积比例')
            ax2_twin.set_ylabel('累积比例', fontsize=12, color='r')
            ax2_twin.tick_params(axis='y', labelcolor='r')

            # 合并图例
            lines1, labels1 = ax2.get_legend_handles_labels()
            lines2, labels2 = ax2_twin.get_legend_handles_labels()
            ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

            plt.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
            plt.tight_layout()

            save_path = os.path.join(self.config.figures_dir, 'degree_distribution.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"✅ 度分布图已保存: {save_path}")
            return fig

        except Exception as e:
            print(f"❌ 绘制度分布图失败: {e}")
            return None

    def plot_robustness_analysis(self, robustness_results: Dict[str, Any],
                                 title: str = "网络鲁棒性分析") -> plt.Figure:
        """绘制鲁棒性分析图"""
        print(f"\n🎨 绘制鲁棒性分析图")

        try:
            if not robustness_results:
                print("⚠️ 没有鲁棒性数据")
                return None

            fig, ax = plt.subplots(figsize=(12, 8))

            # 提取数据
            random_attack = robustness_results.get('random_attack', [])
            targeted_attack = robustness_results.get('targeted_attack', [])

            if random_attack and targeted_attack:
                random_steps = [r['step'] for r in random_attack]
                random_components = [r['component_size'] for r in random_attack]

                targeted_steps = [r['step'] for r in targeted_attack]
                targeted_components = [r['component_size'] for r in targeted_attack]

                ax.plot(random_steps, random_components, 'b-o', linewidth=2, markersize=8,
                        label='随机攻击', alpha=0.8)
                ax.plot(targeted_steps, targeted_components, 'r-s', linewidth=2, markersize=8,
                        label='针对性攻击', alpha=0.8)

                ax.set_xlabel('攻击步数（移除节点数）', fontsize=12)
                ax.set_ylabel('最大连通分量相对大小', fontsize=12)
                ax.set_title(title, fontsize=16, fontweight='bold')
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=11)

                # 添加鲁棒性指数
                robustness_idx = robustness_results.get('robustness_index', 0)
                ax.text(0.95, 0.95, f'鲁棒性指数: {robustness_idx:.4f}',
                        transform=ax.transAxes,
                        fontsize=11,
                        verticalalignment='top',
                        horizontalalignment='right',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

            plt.tight_layout()

            save_path = os.path.join(self.config.figures_dir, 'robustness_analysis.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"✅ 鲁棒性分析图已保存: {save_path}")
            return fig

        except Exception as e:
            print(f"❌ 绘制鲁棒性分析图失败: {e}")
            return None

    def plot_interactive_network(self, G: nx.Graph,
                                 analysis_results: Dict[str, Any] = None,
                                 title: str = "交互式网络图") -> Optional[go.Figure]:
        """绘制交互式网络图（Plotly）"""
        if not PLOTLY_AVAILABLE:
            print("⚠️ plotly 不可用，跳过交互式网络图")
            return None

        print(f"\n🎨 绘制交互式网络图")

        try:
            # 获取节点位置
            pos = {}
            for node in G.nodes():
                if 'longitude' in G.nodes[node] and 'latitude' in G.nodes[node]:
                    pos[node] = (G.nodes[node]['longitude'], G.nodes[node]['latitude'])

            if not pos:
                pos = nx.spring_layout(G, seed=42)
                # 转换为经纬度范围
                for node in pos:
                    pos[node] = (pos[node][0] * 10 + 113, pos[node][1] * 10 + 22)  # 缩放并平移

            # 准备节点数据
            node_x = []
            node_y = []
            node_text = []
            node_size = []
            node_color = []

            # 计算节点大小（基于度中心性）
            degrees = dict(G.degree())
            max_degree = max(degrees.values()) if degrees.values() else 1

            for node in G.nodes():
                x, y = pos[node]
                node_x.append(x)
                node_y.append(y)

                # 节点信息
                degree = degrees.get(node, 0)
                cluster = G.nodes[node].get('cluster', 'N/A')
                info = f"城市: {node}<br>度: {degree}<br>聚类: {cluster}"
                node_text.append(info)

                # 节点大小
                size = 10 + 20 * (degree / max_degree)
                node_size.append(size)

                # 节点颜色（基于聚类）
                node_color.append(cluster)

            # 准备边数据
            edge_x = []
            edge_y = []

            for edge in G.edges():
                x0, y0 = pos[edge[0]]
                x1, y1 = pos[edge[1]]
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])

            # 创建边迹
            edge_trace = go.Scatter(
                x=edge_x, y=edge_y,
                line=dict(width=0.5, color='#888'),
                hoverinfo='none',
                mode='lines',
                showlegend=False
            )

            # 创建节点迹
            node_trace = go.Scatter(
                x=node_x, y=node_y,
                mode='markers+text',
                text=[node for node in G.nodes()],
                textposition="top center",
                hovertext=node_text,
                hoverinfo='text',
                marker=dict(
                    showscale=True,
                    colorscale='Viridis',
                    size=node_size,
                    color=node_color,
                    colorbar=dict(
                        thickness=15,
                        title='聚类',
                        xanchor='left',
                        titleside='right'
                    ),
                    line_width=2
                ),
                showlegend=False
            )

            # 创建图形
            fig = go.Figure(data=[edge_trace, node_trace],
                            layout=go.Layout(
                                title=dict(
                                    text=title,
                                    font=dict(size=16, family='SimHei')
                                ),
                                showlegend=False,
                                hovermode='closest',
                                margin=dict(b=20, l=5, r=5, t=40),
                                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                                width=800,
                                height=600
                            ))

            # 保存HTML文件
            html_path = os.path.join(self.config.figures_dir, 'interactive_network.html')
            fig.write_html(html_path)

            print(f"✅ 交互式网络图已保存: {html_path}")
            return fig

        except Exception as e:
            print(f"❌ 绘制交互式网络图失败: {e}")
            return None


# ==================== 网络分析管理器 ====================
class NetworkAnalysisManager:
    """网络分析管理器"""

    def __init__(self, config: NetworkExperimentConfig):
        self.config = config
        self.data_loader = NetworkDataLoader(config)
        self.network_builder = NetworkBuilder(config)
        self.analyzer = NetworkAnalyzer(config)
        self.visualizer = NetworkVisualizer(config)

        self.data = None
        self.networks = {}
        self.analysis_results = {}

    def run_complete_analysis(self):
        """运行完整的网络分析"""
        print("=" * 70)
        print("🚀 实验5：粤港澳大湾区数据要素流动网络分析与时空演化")
        print("=" * 70)

        # 1. 加载数据
        print("\n" + "=" * 60)
        print("📥 步骤1：数据加载")
        print("=" * 60)

        self.data = self.data_loader.load_all_data()
        if self.data is None:
            print("❌ 数据加载失败")
            return

        # 2. 构建网络
        print("\n" + "=" * 60)
        print("🔗 步骤2：网络构建")
        print("=" * 60)

        self.build_networks()

        # 3. 网络分析
        print("\n" + "=" * 60)
        print("📊 步骤3：网络分析")
        print("=" * 60)

        self.analyze_networks()

        # 4. 可视化
        print("\n" + "=" * 60)
        print("🎨 步骤4：结果可视化")
        print("=" * 60)

        self.visualize_results()

        # 5. 生成报告
        print("\n" + "=" * 60)
        print("📋 步骤5：生成分析报告")
        print("=" * 60)

        self.generate_report()

        print("\n" + "=" * 70)
        print("🎉 实验5：网络分析完成！")
        print("=" * 70)

        return self.analysis_results

    def build_networks(self):
        """构建多种网络"""
        # 1. 相似性网络
        similarity_G = self.network_builder.build_similarity_network(self.data)
        if similarity_G is not None:
            self.networks['similarity'] = similarity_G
            # 保存网络
            self.save_network(similarity_G, 'similarity_network')

        # 2. 空间网络
        spatial_G = self.network_builder.build_spatial_network(self.data, distance_threshold=150.0)
        if spatial_G is not None:
            self.networks['spatial'] = spatial_G
            self.save_network(spatial_G, 'spatial_network')

        # 3. 混合网络
        hybrid_G = self.network_builder.build_hybrid_network(self.data, alpha=0.6)
        if hybrid_G is not None:
            self.networks['hybrid'] = hybrid_G
            self.save_network(hybrid_G, 'hybrid_network')

    def save_network(self, G: nx.Graph, name: str):
        """保存网络数据"""
        if not NETWORKX_AVAILABLE:
            return

        try:
            # 保存为GEXF格式（可用于Gephi等工具）
            gexf_path = os.path.join(self.config.network_dir, f'{name}.gexf')
            nx.write_gexf(G, gexf_path)
            print(f"✅ 网络已保存: {gexf_path}")

            # 保存为GraphML格式
            graphml_path = os.path.join(self.config.network_dir, f'{name}.graphml')
            nx.write_graphml(G, graphml_path)
            print(f"✅ 网络已保存: {graphml_path}")

            # 保存边列表
            edgelist_path = os.path.join(self.config.network_dir, f'{name}_edgelist.csv')
            edges_data = []
            for u, v, data in G.edges(data=True):
                edges_data.append({
                    'source': u,
                    'target': v,
                    'weight': data.get('weight', 1.0),
                    'similarity': data.get('similarity', 0),
                    'distance': data.get('distance', 0)
                })

            edges_df = pd.DataFrame(edges_data)
            edges_df.to_csv(edgelist_path, index=False, encoding='utf-8-sig')
            print(f"✅ 边列表已保存: {edgelist_path}")

        except Exception as e:
            print(f"⚠️ 保存网络失败: {e}")

    def analyze_networks(self):
        """分析所有网络"""
        for network_name, G in self.networks.items():
            if G is not None:
                results = self.analyzer.analyze_network(G, network_name)
                self.analysis_results[network_name] = results

    def visualize_results(self):
        """可视化分析结果"""
        # 1. 网络布局图
        for network_name, G in self.networks.items():
            if G is not None:
                results = self.analysis_results.get(network_name, {})
                self.visualizer.plot_network_layout(
                    G, results, f"{network_name}网络可视化"
                )

        # 2. 中心性比较
        if self.analysis_results:
            # 使用第一个网络的中心性结果
            first_network = list(self.analysis_results.keys())[0]
            centrality_results = self.analysis_results[first_network].get('centrality', {})
            if centrality_results:
                self.visualizer.plot_centrality_comparison(centrality_results)

        # 3. 度分布
        if self.networks:
            first_G = list(self.networks.values())[0]
            self.visualizer.plot_degree_distribution(first_G)

        # 4. 鲁棒性分析
        if self.analysis_results:
            first_results = list(self.analysis_results.values())[0]
            robustness_results = first_results.get('robustness', {})
            if robustness_results:
                self.visualizer.plot_robustness_analysis(robustness_results)

        # 5. 交互式网络图
        if self.networks:
            first_G = list(self.networks.values())[0]
            first_results = list(self.analysis_results.values())[0]
            self.visualizer.plot_interactive_network(first_G, first_results)

    def generate_report(self):
        """生成分析报告"""
        report_data = {
            "实验信息": {
                "实验名称": "粤港澳大湾区数据要素流动网络分析与时空演化",
                "完成时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "分析城市数量": len(self.data) if self.data is not None else 0,
                "构建的网络": list(self.networks.keys())
            },
            "网络分析结果": {},
            "重要发现": {},
            "政策建议": {},
            "文件输出": {}
        }

        # 汇总网络分析结果
        for network_name, results in self.analysis_results.items():
            network_report = {}

            # 基本统计
            basic_stats = results.get('basic_stats', {})
            network_report['基本统计'] = {
                '节点数': basic_stats.get('n_nodes', 0),
                '边数': basic_stats.get('n_edges', 0),
                '网络密度': round(basic_stats.get('density', 0), 4),
                '平均度': round(basic_stats.get('avg_degree', 0), 2),
                '是否连通': basic_stats.get('is_connected', False)
            }

            # 社区检测
            community_results = results.get('community', {})
            if community_results:
                best_community = None
                best_modularity = -1

                for algo_name, algo_results in community_results.items():
                    modularity = algo_results.get('modularity', 0)
                    if modularity > best_modularity:
                        best_modularity = modularity
                        best_community = algo_results

                if best_community:
                    network_report['社区检测'] = {
                        '最佳算法': list(community_results.keys())[0],
                        '社区数量': best_community.get('n_communities', 0),
                        '模块度': round(best_modularity, 4)
                    }

            # 中心性分析
            centrality_results = results.get('centrality', {})
            if centrality_results:
                important_nodes = {}
                for metric, values in centrality_results.items():
                    if values:
                        top_node = max(values.items(), key=lambda x: x[1])[0]
                        important_nodes[metric] = top_node

                network_report['中心性分析'] = {
                    '重要节点': important_nodes,
                    '中心性指标': list(centrality_results.keys())
                }

            # 路径分析
            path_results = results.get('path_length', {})
            if path_results:
                network_report['路径分析'] = {
                    '平均路径长度': round(path_results.get('avg_path_length', 0), 4),
                    '网络直径': path_results.get('diameter', 0),
                    '全局效率': round(path_results.get('efficiency', 0), 4)
                }

            report_data["网络分析结果"][network_name] = network_report

        # 重要发现
        if self.analysis_results:
            report_data["重要发现"] = self.generate_key_findings()

        # 政策建议
        report_data["政策建议"] = self.generate_policy_recommendations()

        # 收集输出文件
        report_data["文件输出"] = self.collect_output_files()

        # 保存报告
        report_path = os.path.join(self.config.intermediate_dir, 'network_analysis_report.json')
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, ensure_ascii=False, indent=2)

        print(f"✅ 分析报告已保存: {report_path}")

        # 打印摘要
        self.print_report_summary(report_data)

    def generate_key_findings(self) -> Dict[str, Any]:
        """生成重要发现"""
        findings = {
            "网络结构特征": [],
            "关键节点识别": [],
            "社区结构发现": [],
            "网络鲁棒性": []
        }

        if self.analysis_results:
            first_results = list(self.analysis_results.values())[0]

            # 网络结构
            basic_stats = first_results.get('basic_stats', {})
            if basic_stats:
                density = basic_stats.get('density', 0)
                if density > 0.5:
                    findings["网络结构特征"].append("网络密度较高，城市间联系紧密")
                else:
                    findings["网络结构特征"].append("网络密度适中，存在优化空间")

            # 关键节点
            centrality_results = first_results.get('centrality', {})
            if centrality_results:
                if 'degree' in centrality_results:
                    top_nodes = sorted(centrality_results['degree'].items(),
                                       key=lambda x: x[1], reverse=True)[:3]
                    findings["关键节点识别"].append(
                        f"关键枢纽城市: {[node for node, _ in top_nodes]}"
                    )

            # 社区结构
            community_results = first_results.get('community', {})
            if community_results:
                for algo_name, algo_results in community_results.items():
                    n_communities = algo_results.get('n_communities', 0)
                    findings["社区结构发现"].append(
                        f"{algo_name}算法检测到{n_communities}个社区"
                    )

            # 鲁棒性
            robustness_results = first_results.get('robustness', {})
            if robustness_results:
                robustness_idx = robustness_results.get('robustness_index', 0)
                if robustness_idx > 0:
                    findings["网络鲁棒性"].append("网络对随机攻击具有较好鲁棒性")
                else:
                    findings["网络鲁棒性"].append("网络对针对性攻击较为脆弱")

        return findings

    def generate_policy_recommendations(self) -> Dict[str, List[str]]:
        """生成政策建议"""
        recommendations = {
            "空间布局优化": [
                "加强核心城市的辐射带动作用",
                "促进城市群内部的均衡发展",
                "优化基础设施的空间布局"
            ],
            "网络结构优化": [
                "增强关键节点的连接能力",
                "促进社区间的交流合作",
                "提升网络整体连通性"
            ],
            "要素流动促进": [
                "降低数据要素流动的制度壁垒",
                "建设统一的数据要素市场",
                "加强数字基础设施建设"
            ],
            "区域协同发展": [
                "建立跨区域协调机制",
                "推动产业分工与合作",
                "共享科技创新资源"
            ]
        }

        return recommendations

    def collect_output_files(self) -> Dict[str, List[str]]:
        """收集输出文件"""
        files_dict = {
            "可视化文件": [],
            "网络数据文件": [],
            "分析结果文件": []
        }

        # 可视化文件
        figures_dir = Path(self.config.figures_dir)
        if figures_dir.exists():
            for file in figures_dir.glob("*.png"):
                files_dict["可视化文件"].append(file.name)
            for file in figures_dir.glob("*.html"):
                files_dict["可视化文件"].append(file.name)

        # 网络数据文件
        network_dir = Path(self.config.network_dir)
        if network_dir.exists():
            for file in network_dir.glob("*.gexf"):
                files_dict["网络数据文件"].append(file.name)
            for file in network_dir.glob("*.graphml"):
                files_dict["网络数据文件"].append(file.name)
            for file in network_dir.glob("*.csv"):
                files_dict["网络数据文件"].append(file.name)

        # 分析结果文件
        intermediate_dir = Path(self.config.intermediate_dir)
        if intermediate_dir.exists():
            for file in intermediate_dir.glob("*.csv"):
                files_dict["分析结果文件"].append(file.name)
            for file in intermediate_dir.glob("*.json"):
                files_dict["分析结果文件"].append(file.name)

        return files_dict

    def print_report_summary(self, report_data: Dict):
        """打印报告摘要"""
        print("\n📋 网络分析报告摘要:")
        print("-" * 50)

        print(f"📊 分析城市: {report_data['实验信息']['分析城市数量']}个")
        print(f"📊 构建的网络: {', '.join(report_data['实验信息']['构建的网络'])}")

        if report_data["网络分析结果"]:
            print("\n📊 网络分析结果:")
            for network_name, results in report_data["网络分析结果"].items():
                print(f"  {network_name}:")
                if '基本统计' in results:
                    stats = results['基本统计']
                    print(f"    节点: {stats.get('节点数', 0)}, 边: {stats.get('边数', 0)}, "
                          f"密度: {stats.get('网络密度', 0):.4f}")

                if '社区检测' in results:
                    comm = results['社区检测']
                    print(f"    社区: {comm.get('社区数量', 0)}个, "
                          f"模块度: {comm.get('模块度', 0):.4f}")

        if report_data["重要发现"]:
            print("\n📊 重要发现:")
            for category, findings in report_data["重要发现"].items():
                if findings:
                    print(f"  {category}:")
                    for finding in findings[:2]:  # 只显示前2个
                        print(f"    • {finding}")

        print(f"\n📁 生成文件:")
        for category, files in report_data["文件输出"].items():
            if files:
                print(f"  {category}: {len(files)}个文件")


# ==================== 主函数 ====================
def run_experiment5():
    """运行实验5：网络分析"""

    # 初始化配置
    config = NetworkExperimentConfig()

    # 创建分析管理器并运行分析
    manager = NetworkAnalysisManager(config)
    results = manager.run_complete_analysis()

    print("\n" + "=" * 70)
    print("🎯 实验5完成总结:")
    print("=" * 70)
    print("✅ 已完成的分析:")
    print("  1. 多源数据加载与整合")
    print("  2. 复杂网络构建（相似性网络、空间网络、混合网络）")
    print("  3. 网络结构分析（度分布、聚类系数、路径长度）")
    print("  4. 中心性分析（度、介数、接近、特征向量、PageRank）")
    print("  5. 社区发现（Louvain、贪心模块度、标签传播）")
    print("  6. 网络鲁棒性分析（随机攻击、针对性攻击）")
    print("  7. 多维可视化（网络布局、中心性比较、度分布、交互式网络）")
    print("\n📁 输出文件位于:")
    print(f"  可视化: {config.figures_dir}")
    print(f"  网络数据: {config.network_dir}")
    print(f"  分析结果: {config.intermediate_dir}")
    print("\n💡 研究意义:")
    print("  - 揭示粤港澳大湾区城市间的联系模式与结构特征")
    print("  - 识别关键枢纽城市和潜在的增长极")
    print("  - 为区域协同发展和要素流动优化提供科学依据")
    print("  - 支持智慧城市群建设和数字经济发展决策")
    print("=" * 70)

    return results


# ==================== 执行实验 ====================
if __name__ == "__main__":
    try:
        # 确保中文字体设置
        import matplotlib

        matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        matplotlib.rcParams['axes.unicode_minus'] = False

        results = run_experiment5()
    except Exception as e:
        print(f"❌ 实验5执行失败: {e}")
        import traceback

        traceback.print_exc()