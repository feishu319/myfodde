"""
实验3：粤港澳大湾区数据要素流动聚类与分类分析
功能：无监督聚类 + 有监督分类 + 判别分析 + 结果可视化
依赖：实验2输出的主成分得分或标准化数据
修复版本：解决distutils兼容性问题 + 优化中文编码 + 修复dataclass错误
Windows系统专用版本
"""

import sys
import os
import warnings

# ==================== Windows中文编码修复 ====================
def fix_windows_chinese_encoding():
    """修复Windows系统中文编码问题"""
    import locale
    import codecs

    # Windows特定设置
    if sys.platform.startswith('win'):
        # 设置控制台编码为UTF-8
        try:
            # 设置系统区域设置为中文
            locale.setlocale(locale.LC_ALL, 'Chinese_China.936')
        except:
            try:
                locale.setlocale(locale.LC_ALL, 'zh_CN.UTF-8')
            except:
                pass

        # 修复Windows控制台编码
        try:
            # Python 3.7+
            sys.stdout.reconfigure(encoding='utf-8')
            sys.stderr.reconfigure(encoding='utf-8')
        except:
            try:
                # Python 3.6及以下
                import io
                sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
                sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
            except:
                pass

# 执行中文编码修复
fix_windows_chinese_encoding()

# ==================== 修复 distutils 兼容性问题 ====================
def fix_distutils_import():
    """解决 sklearn_extra 中 distutils 导入问题"""
    try:
        # 尝试从 setuptools 导入
        from setuptools._distutils.version import LooseVersion
        sys.modules['distutils.version'] = sys.modules['setuptools._distutils.version']
        print("✅ 使用 setuptools 中的 distutils 模块")
    except ImportError:
        try:
            # 尝试安装 setuptools
            import subprocess
            subprocess.check_call([sys.executable, "-m", "pip", "install", "setuptools", "-q"])
            from setuptools._distutils.version import LooseVersion
            sys.modules['distutils.version'] = sys.modules['setuptools._distutils.version']
            print("✅ 已安装并导入 setuptools")
        except:
            try:
                # 尝试使用 packaging 作为替代
                from packaging.version import Version

                # 创建 LooseVersion 的替代品
                class LooseVersion:
                    def __init__(self, vstring):
                        self._version = Version(vstring)
                        self.vstring = vstring

                    def __str__(self):
                        return str(self._version)

                    def __repr__(self):
                        return f"LooseVersion('{self.vstring}')"

                    def __lt__(self, other):
                        if isinstance(other, LooseVersion):
                            return self._version < other._version
                        return self._version < Version(str(other))

                    def __le__(self, other):
                        if isinstance(other, LooseVersion):
                            return self._version <= other._version
                        return self._version <= Version(str(other))

                    def __eq__(self, other):
                        if isinstance(other, LooseVersion):
                            return self._version == other._version
                        return self._version == Version(str(other))

                    def __ge__(self, other):
                        if isinstance(other, LooseVersion):
                            return self._version >= other._version
                        return self._version >= Version(str(other))

                    def __gt__(self, other):
                        if isinstance(other, LooseVersion):
                            return self._version > other._version
                        return self._version > Version(str(other))

                # 注入到 sys.modules
                import types
                distutils_version_module = types.ModuleType('distutils.version')
                distutils_version_module.LooseVersion = LooseVersion
                sys.modules['distutils.version'] = distutils_version_module
                print("✅ 使用 packaging 作为 distutils 替代")
            except ImportError:
                # 安装 packaging
                import subprocess
                subprocess.check_call([sys.executable, "-m", "pip", "install", "packaging", "-q"])
                from packaging.version import Version

                class LooseVersion:
                    def __init__(self, vstring):
                        self.vstring = vstring
                        # 简单解析版本号
                        self.parts = []
                        for part in vstring.split('.'):
                            try:
                                self.parts.append(int(part))
                            except ValueError:
                                self.parts.append(part)
                        self.parts = tuple(self.parts)

                    def __str__(self):
                        return self.vstring

                    def __repr__(self):
                        return f"LooseVersion('{self.vstring}')"

                    def _compare(self, other):
                        if isinstance(other, str):
                            other = LooseVersion(other)

                        # 简单比较算法
                        for i in range(max(len(self.parts), len(other.parts))):
                            a = self.parts[i] if i < len(self.parts) else 0
                            b = other.parts[i] if i < len(other.parts) else 0

                            if isinstance(a, int) and isinstance(b, int):
                                if a < b:
                                    return -1
                                elif a > b:
                                    return 1
                            else:
                                sa = str(a)
                                sb = str(b)
                                if sa < sb:
                                    return -1
                                elif sa > sb:
                                    return 1
                        return 0

                    def __lt__(self, other):
                        return self._compare(other) < 0

                    def __le__(self, other):
                        return self._compare(other) <= 0

                    def __eq__(self, other):
                        return self._compare(other) == 0

                    def __ge__(self, other):
                        return self._compare(other) >= 0

                    def __gt__(self, other):
                        return self._compare(other) > 0

                class DistutilsVersionModule:
                    LooseVersion = LooseVersion

                import types
                distutils_version_module = types.ModuleType('distutils.version')
                distutils_version_module.LooseVersion = LooseVersion
                sys.modules['distutils.version'] = distutils_version_module
                print("✅ 创建了自定义的 LooseVersion 实现")

# 执行修复
fix_distutils_import()

# ==================== 导入其他库 ====================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any, Optional, Union
from dataclasses import dataclass, field
import json
from pathlib import Path

# 机器学习库
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.cluster import SpectralClustering
warnings.filterwarnings('ignore')  # 忽略无关警告

# Windows中文显示配置
def setup_windows_chinese_font():
    """设置Windows系统中文显示字体"""
    import matplotlib

    # Windows系统字体设置
    font_name = 'SimHei'  # Windows自带黑体
    matplotlib.rcParams['font.sans-serif'] = [font_name, 'Microsoft YaHei', 'SimSun', 'Arial Unicode MS']
    matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

    # 检查字体是否可用
    from matplotlib import font_manager
    font_names = [f.name for f in font_manager.fontManager.ttflist]
    if font_name not in font_names:
        print(f"⚠️ 字体 {font_name} 未找到，尝试使用替代字体")
        # 尝试其他中文字体
        chinese_fonts = ['Microsoft YaHei', 'SimSun', 'FangSong', 'KaiTi', 'Arial Unicode MS']
        for font in chinese_fonts:
            if font in font_names:
                matplotlib.rcParams['font.sans-serif'] = [font]
                print(f"✅ 使用字体: {font}")
                return font

    return font_name

# 应用中文字体设置
chinese_font = setup_windows_chinese_font()

# 条件导入 sklearn_extra 和 fcmeans
try:
    from sklearn_extra.cluster import KMedoids
    SKLEARN_EXTRA_AVAILABLE = True
except ImportError as e:
    print(f"⚠️ sklearn_extra 不可用: {e}")
    print("  KMedoids 聚类将被跳过")
    SKLEARN_EXTRA_AVAILABLE = False
    # 创建 KMedoids 的替代类
    class KMedoids:
        def __init__(self, **kwargs):
            raise ImportError("sklearn_extra 未安装，无法使用 KMedoids")

try:
    from fcmeans import FCM
    FCMEANS_AVAILABLE = True
except ImportError as e:
    print(f"⚠️ fcmeans 不可用: {e}")
    print("  Fuzzy C-Means 聚类将被跳过")
    FCMEANS_AVAILABLE = False
    # 创建 FCM 的替代类
    class FCM:
        def __init__(self, **kwargs):
            raise ImportError("fcmeans 未安装，无法使用 Fuzzy C-Means")

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score, davies_bouldin_score,
    confusion_matrix, classification_report, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score, roc_curve
)
from sklearn.decomposition import PCA

# 高级聚类评估
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

# 可视化
from mpl_toolkits.mplot3d import Axes3D
from scipy.cluster.hierarchy import dendrogram, linkage

# 网络可视化 - 条件导入
try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    print("⚠️ networkx 不可用，网络可视化功能将被禁用")
    NETWORKX_AVAILABLE = False

warnings.filterwarnings('ignore')
np.random.seed(42)


# ==================== 配置类 ====================
@dataclass
class ExperimentConfig:
    """实验配置类"""
    # 数据路径
    input_data_path: str = "processed_data/intermediate/pca_city_scores_2023.csv"
    raw_data_path: str = "processed_data/clean_data/clean_data_raw_scale.csv"

    # 输出路径
    save_root: str = "processed_data"
    figures_dir: str = "processed_data/figures/clustering"
    intermediate_dir: str = "processed_data/intermediate/clustering"

    # 聚类配置 - 使用default_factory修复可变默认值问题
    n_clusters_range: range = field(default_factory=lambda: range(2, 8))
    clustering_algorithms: List[str] = field(default_factory=list)

    # 判别分析配置
    test_size: float = 0.2
    cv_folds: int = 5
    random_state: int = 42

    # 可视化配置
    plot_style: str = "seaborn-v0_8-darkgrid"
    color_palette: List[str] = field(default_factory=list)

    # 编码配置 - Windows专用
    default_encoding: str = "utf-8-sig"  # Windows Excel兼容编码
    fallback_encodings: List[str] = field(default_factory=lambda: ["gbk", "gb2312", "cp936", "utf-8", "latin1"])

    def __post_init__(self):
        """初始化配置"""
        # 初始化聚类算法列表
        if not self.clustering_algorithms:
            self.clustering_algorithms = [
                'kmeans', 'hierarchical', 'dbscan', 'gmm', 'spectral'
            ]

            # 根据可用性添加额外算法
            if SKLEARN_EXTRA_AVAILABLE:
                self.clustering_algorithms.append('kmedoids')
            if FCMEANS_AVAILABLE:
                self.clustering_algorithms.append('fuzzy_cmeans')

        # 初始化颜色调色板
        if not self.color_palette:
            try:
                import matplotlib.cm as cm
                self.color_palette = [cm.tab20(i) for i in range(20)]
            except:
                self.color_palette = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
                                      '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']

        # 创建输出目录
        os.makedirs(self.figures_dir, exist_ok=True)
        os.makedirs(self.intermediate_dir, exist_ok=True)

        print(f"✅ 实验配置初始化完成")
        print(f"📁 输出目录: {self.figures_dir}")
        print(f"📁 数据目录: {self.intermediate_dir}")


# ==================== Windows数据加载器 ====================
class WindowsDataLoader:
    """Windows系统数据加载与预处理类"""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.encoding_detected = None

    def detect_file_encoding(self, filepath: str) -> str:
        """自动检测文件编码 - Windows版本"""
        if not os.path.exists(filepath):
            return self.config.default_encoding

        try:
            # 尝试导入chardet
            import chardet

            # 读取文件的一部分来检测编码
            with open(filepath, 'rb') as f:
                raw_data = f.read(10000)

            result = chardet.detect(raw_data)
            encoding = result['encoding']
            confidence = result['confidence']

            if encoding is None:
                return self.config.default_encoding

            # Windows常见编码转换
            if encoding.lower() in ['gb2312', 'gbk', 'gb18030', 'cp936']:
                return 'gbk'
            elif encoding.lower() == 'ascii':
                return self.config.default_encoding
            else:
                return encoding

        except ImportError:
            # 如果没有chardet，使用备选方案
            print("⚠️ chardet未安装，使用备选编码检测")
            return self._try_encodings_manual(filepath)
        except Exception as e:
            print(f"⚠️ 编码检测失败: {e}")
            return self.config.default_encoding

    def _try_encodings_manual(self, filepath: str) -> str:
        """手动尝试多种编码"""
        encodings_to_try = self.config.fallback_encodings

        for encoding in encodings_to_try:
            try:
                with open(filepath, 'r', encoding=encoding, errors='ignore') as f:
                    f.read(100)
                return encoding
            except:
                continue

        return self.config.default_encoding

    def load_pca_scores(self) -> pd.DataFrame:
        """加载实验2的主成分得分 - Windows优化版本"""
        try:
            # 检查文件是否存在
            if not os.path.exists(self.config.input_data_path):
                print(f"⚠️ 文件不存在: {self.config.input_data_path}")
                print("🔄 尝试从原始数据重新生成...")
                return self.load_and_preprocess_raw_data()

            # 尝试多种编码读取
            df = None
            encodings_to_try = [self.config.default_encoding] + self.config.fallback_encodings

            for encoding in encodings_to_try:
                try:
                    print(f"📖 尝试使用 {encoding} 编码读取...")
                    df = pd.read_csv(self.config.input_data_path,
                                   index_col=0,
                                   encoding=encoding)
                    self.encoding_detected = encoding
                    print(f"✅ 使用 {encoding} 编码成功读取文件")
                    break
                except Exception as e:
                    print(f"  ❌ {encoding} 失败: {str(e)[:50]}...")
                    continue

            if df is None:
                print("❌ 所有编码尝试都失败，尝试从原始数据生成")
                return self.load_and_preprocess_raw_data()

            # 修复列名（处理可能的乱码）
            df = self._fix_column_names(df)

            print(f"✅ 成功加载PCA得分数据，形状: {df.shape}")
            print(f"📊 使用编码: {self.encoding_detected}")
            print(f"📊 数据预览:")
            print(df.head())

            return df

        except Exception as e:
            print(f"❌ 数据加载失败: {e}")
            # 创建示例数据以便继续运行
            print("⚠️ 创建示例数据继续运行...")
            return self.create_sample_data()

    def _fix_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """修复中文列名乱码问题"""
        original_columns = df.columns.tolist()

        # 检查是否有需要修复的列名
        need_fix = False
        for col in original_columns:
            if not isinstance(col, str):
                continue
            # 检查是否包含乱码字符
            if '�' in col or 'ï»¿' in col:
                need_fix = True
                break

        if not need_fix:
            return df

        print("🔧 检测到可能乱码的列名，尝试修复...")

        # 尝试不同编码转换
        fixed_columns = []
        for col in original_columns:
            if isinstance(col, str):
                # 常见乱码修复
                fixed_col = col

                # 修复UTF-8 BOM
                if col.startswith('\ufeff'):
                    fixed_col = col[1:]

                # 尝试编码转换
                try:
                    # 常见乱码转换
                    if 'å' in col or 'æ' in col or 'ç' in col:
                        # 可能是latin1编码的中文
                        try:
                            fixed_col = col.encode('latin1').decode('gbk')
                        except:
                            pass
                except:
                    fixed_col = col
            else:
                fixed_col = col

            fixed_columns.append(fixed_col)

        # 如果修复了列名，更新DataFrame
        if fixed_columns != original_columns:
            print(f"🔧 列名修复: {original_columns[:3]}... -> {fixed_columns[:3]}...")
            df.columns = fixed_columns

        return df

    def load_and_preprocess_raw_data(self) -> pd.DataFrame:
        """从原始数据加载并预处理"""
        try:
            # 检查原始数据文件
            if not os.path.exists(self.config.raw_data_path):
                print(f"❌ 原始数据文件不存在: {self.config.raw_data_path}")
                return self.create_sample_data()

            # 尝试多种编码读取原始数据
            df_raw = None
            encodings_to_try = [self.config.default_encoding] + self.config.fallback_encodings

            for encoding in encodings_to_try:
                try:
                    df_raw = pd.read_csv(self.config.raw_data_path, encoding=encoding)
                    print(f"✅ 使用 {encoding} 编码成功加载原始数据")
                    break
                except Exception as e:
                    print(f"  ❌ {encoding} 编码失败: {str(e)[:50]}...")
                    continue

            if df_raw is None:
                raise ValueError(f"无法读取文件 {self.config.raw_data_path}")

            # 显示数据信息
            print(f"📊 原始数据形状: {df_raw.shape}")
            print(f"📊 原始数据列名: {df_raw.columns.tolist()}")

            # 检查必要列
            year_columns = [col for col in df_raw.columns if '年' in str(col) or 'year' in str(col).lower()]
            if not year_columns:
                raise ValueError("数据中缺少'年份'列")

            # 使用找到的年份列
            year_col = year_columns[0]
            if year_col != '年份':
                df_raw = df_raw.rename(columns={year_col: '年份'})
                print(f"⚠️ 使用 '{year_col}' 列作为年份列，重命名为'年份'")

            # 获取最新年份的数据
            if 2023 in df_raw['年份'].unique():
                df_2023 = df_raw[df_raw['年份'] == 2023].copy()
            else:
                latest_year = df_raw['年份'].max()
                print(f"⚠️ 2023年数据不存在，使用最新年份 {latest_year}")
                df_2023 = df_raw[df_raw['年份'] == latest_year].copy()

            # 查找城市列
            city_columns = [col for col in df_2023.columns if '市' in str(col) or '城' in str(col) or 'city' in str(col).lower()]
            if not city_columns:
                # 如果没有城市列，创建默认索引
                print("⚠️ 没有找到城市列，使用默认索引")
                df_2023['城市'] = [f'城市_{i+1}' for i in range(len(df_2023))]
                city_col = '城市'
            else:
                city_col = city_columns[0]
                if city_col != '城市':
                    df_2023 = df_2023.rename(columns={city_col: '城市'})
                    print(f"⚠️ 使用 '{city_col}' 列作为城市列，重命名为'城市'")

            # 分离标识列和数值列
            id_cols = ['城市', '年份']
            numeric_cols = [col for col in df_2023.columns
                          if col not in id_cols and pd.api.types.is_numeric_dtype(df_2023[col])]

            if len(numeric_cols) == 0:
                raise ValueError("没有找到数值型列")

            print(f"📊 数值型列数量: {len(numeric_cols)}")
            print(f"📊 前5个数值型列: {numeric_cols[:5]}")

            # 数据预处理
            X = df_2023[numeric_cols].copy()

            # 处理缺失值
            X = X.fillna(X.mean())

            # 标准化
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            X_scaled = pd.DataFrame(X_scaled, columns=numeric_cols,
                                  index=df_2023['城市'].values)

            # PCA降维
            pca = PCA(n_components=0.85)  # 保留85%方差
            pca_scores = pca.fit_transform(X_scaled)
            n_components = pca_scores.shape[1]

            # 创建DataFrame
            columns = [f'PC{i + 1}' for i in range(n_components)]
            df_scores = pd.DataFrame(pca_scores, columns=columns,
                                   index=df_2023['城市'].values)

            print(f"✅ 从原始数据生成PCA得分，形状: {df_scores.shape}")
            print(f"✅ PCA解释方差比例: {pca.explained_variance_ratio_.sum():.2%}")

            # 保存生成的PCA得分
            output_path = "processed_data/intermediate/pca_city_scores_generated.csv"
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            df_scores.to_csv(output_path, encoding='utf-8-sig')
            print(f"✅ 生成的PCA得分已保存到: {output_path}")

            return df_scores

        except Exception as e:
            print(f"❌ 原始数据处理失败: {e}")
            import traceback
            traceback.print_exc()
            return self.create_sample_data()

    def create_sample_data(self) -> pd.DataFrame:
        """创建示例数据（仅用于测试）"""
        cities = ['广州', '深圳', '珠海', '佛山', '惠州', '东莞', '中山', '江门', '肇庆', '香港', '澳门']
        np.random.seed(42)

        # 创建示例PCA得分
        n_cities = len(cities)
        n_pcs = 3
        data = np.random.randn(n_cities, n_pcs) * 2 + np.random.randn(n_cities, 1) * 5

        df = pd.DataFrame(data, columns=[f'PC{i+1}' for i in range(n_pcs)], index=cities)
        print(f"✅ 创建了示例数据，形状: {df.shape}")
        return df

    def prepare_classification_data(self, cluster_labels: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        """准备分类数据"""
        X = self.load_pca_scores().values
        y = cluster_labels.values

        # 确保类别平衡（如果某些类别样本太少）
        label_counts = pd.Series(y).value_counts()
        if (label_counts < 2).any():
            print(f"⚠️ 某些类别样本过少: {label_counts}")
            # 合并小样本类别到最近的类别
            min_samples = 2
            small_classes = label_counts[label_counts < min_samples].index
            if len(small_classes) > 0:
                print(f"⚠️ 合并小样本类别: {small_classes.tolist()}")
                # 合并到众数类别
                mode_class = label_counts.idxmax()
                y = np.where(np.isin(y, small_classes), mode_class, y)

        return X, y


# ==================== 聚类分析器基类 ====================
class BaseClusterer:
    """聚类分析器基类"""

    def __init__(self, name: str):
        self.name = name
        self.model = None
        self.labels = None
        self.centers = None
        self.silhouette_score = None
        self.calinski_score = None
        self.davies_score = None

    def fit(self, X: np.ndarray, **kwargs):
        """拟合聚类模型"""
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测聚类标签"""
        if self.model is None:
            raise ValueError("模型未训练")
        return self.model.predict(X)

    def evaluate(self, X: np.ndarray) -> Dict[str, float]:
        """评估聚类效果"""
        if self.labels is None:
            raise ValueError("请先执行fit方法")

        metrics = {}

        # Silhouette Score
        unique_labels = np.unique(self.labels)
        if len(unique_labels) > 1 and -1 not in unique_labels:
            try:
                self.silhouette_score = silhouette_score(X, self.labels)
                metrics['silhouette'] = self.silhouette_score
            except:
                metrics['silhouette'] = np.nan
        else:
            metrics['silhouette'] = np.nan

        # Calinski-Harabasz Index
        try:
            self.calinski_score = calinski_harabasz_score(X, self.labels)
            metrics['calinski_harabasz'] = self.calinski_score
        except:
            metrics['calinski_harabasz'] = np.nan

        # Davies-Bouldin Index
        try:
            self.davies_score = davies_bouldin_score(X, self.labels)
            metrics['davies_bouldin'] = self.davies_score
        except:
            metrics['davies_bouldin'] = np.nan

        return metrics


# ==================== 具体聚类算法实现 ====================
class KMeansClusterer(BaseClusterer):
    """K-Means聚类"""

    def __init__(self):
        super().__init__("K-Means")

    def fit(self, X: np.ndarray, n_clusters: int = 3, **kwargs):
        self.model = KMeans(
            n_clusters=n_clusters,
            init='k-means++',
            n_init=10,
            max_iter=300,
            random_state=42,
            **kwargs
        )
        self.labels = self.model.fit_predict(X)
        self.centers = self.model.cluster_centers_


class HierarchicalClusterer(BaseClusterer):
    """层次聚类"""

    def __init__(self):
        super().__init__("Hierarchical")

    def fit(self, X: np.ndarray, n_clusters: int = 3, linkage_method: str = 'ward', **kwargs):
        self.model = AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage=linkage_method,
            **kwargs
        )
        self.labels = self.model.fit_predict(X)


class DBSCANClusterer(BaseClusterer):
    """DBSCAN密度聚类"""

    def __init__(self):
        super().__init__("DBSCAN")

    def fit(self, X: np.ndarray, eps: float = 0.5, min_samples: int = 2, **kwargs):
        self.model = DBSCAN(
            eps=eps,
            min_samples=min_samples,
            **kwargs
        )
        self.labels = self.model.fit_predict(X)

        # 处理噪声点（标签为-1）
        if -1 in self.labels:
            max_label = np.max(self.labels[self.labels != -1]) if np.any(self.labels != -1) else 0
            self.labels[self.labels == -1] = max_label + 1


class GMMClusterer(BaseClusterer):
    """高斯混合模型聚类"""

    def __init__(self):
        super().__init__("GMM")

    def fit(self, X: np.ndarray, n_clusters: int = 3, **kwargs):
        self.model = GaussianMixture(
            n_components=n_clusters,
            covariance_type='full',
            max_iter=200,
            random_state=42,
            **kwargs
        )
        self.labels = self.model.fit_predict(X)
        self.centers = self.model.means_


class SpectralClusterer(BaseClusterer):
    """谱聚类"""

    def __init__(self):
        super().__init__("Spectral")

    def fit(self, X: np.ndarray, n_clusters: int = 3, **kwargs):
        self.model = SpectralClustering(
            n_clusters=n_clusters,
            affinity='rbf',
            gamma=1.0,
            random_state=42,
            **kwargs
        )
        self.labels = self.model.fit_predict(X)


class KMedoidsClusterer(BaseClusterer):
    """K-Medoids聚类"""

    def __init__(self):
        super().__init__("K-Medoids")

    def fit(self, X: np.ndarray, n_clusters: int = 3, **kwargs):
        if not SKLEARN_EXTRA_AVAILABLE:
            raise ImportError("sklearn_extra 未安装，无法使用 KMedoids")
        self.model = KMedoids(
            n_clusters=n_clusters,
            metric='euclidean',
            init='k-medoids++',
            random_state=42,
            **kwargs
        )
        self.labels = self.model.fit_predict(X)
        self.centers = self.model.cluster_centers_


# ==================== 聚类分析管理器 ====================
class ClusteringManager:
    """聚类分析管理器"""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.data = None
        self.results = {}

    def load_data(self):
        """加载数据"""
        loader = WindowsDataLoader(self.config)
        self.data = loader.load_pca_scores()
        print(f"📊 数据形状: {self.data.shape}")
        return self.data

    def determine_optimal_clusters(self, X: np.ndarray) -> Dict[str, Any]:
        """确定最优聚类数量（多种方法）"""
        print("\n" + "=" * 60)
        print("🔍 确定最优聚类数量")
        print("=" * 60)

        methods_results = {}

        # 1. Elbow Method (SSE曲线)
        print("📈 计算Elbow Method...")
        sse = []
        for k in self.config.n_clusters_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X)
            sse.append(kmeans.inertia_)

        # 计算曲率变化
        sse_diff = np.diff(sse)
        sse_diff2 = np.diff(sse_diff) if len(sse_diff) > 1 else [0]
        elbow_point = np.argmax(np.abs(sse_diff2)) + 2 if len(sse_diff2) > 0 else 3
        elbow_point = min(max(elbow_point, 2), 7)

        methods_results['elbow'] = {
            'scores': sse,
            'recommended_k': elbow_point,
            'all_scores': dict(zip(self.config.n_clusters_range, sse))
        }

        # 2. Silhouette Score
        print("📈 计算Silhouette Score...")
        silhouette_scores = []
        for k in self.config.n_clusters_range:
            if k == 1:
                silhouette_scores.append(0)
                continue
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X)
            try:
                score = silhouette_score(X, labels)
            except:
                score = 0
            silhouette_scores.append(score)

        silhouette_k = self.config.n_clusters_range[np.argmax(silhouette_scores)] if silhouette_scores else 3
        methods_results['silhouette'] = {
            'scores': silhouette_scores,
            'recommended_k': silhouette_k,
            'all_scores': dict(zip(self.config.n_clusters_range, silhouette_scores))
        }

        # 3. Calinski-Harabasz Index
        print("📈 计算Calinski-Harabasz Index...")
        calinski_scores = []
        for k in self.config.n_clusters_range:
            if k == 1:
                calinski_scores.append(0)
                continue
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X)
            try:
                score = calinski_harabasz_score(X, labels)
            except:
                score = 0
            calinski_scores.append(score)

        calinski_k = self.config.n_clusters_range[np.argmax(calinski_scores)] if calinski_scores else 3
        methods_results['calinski'] = {
            'scores': calinski_scores,
            'recommended_k': calinski_k,
            'all_scores': dict(zip(self.config.n_clusters_range, calinski_scores))
        }

        # 4. Davies-Bouldin Index
        print("📈 计算Davies-Bouldin Index...")
        davies_scores = []
        for k in self.config.n_clusters_range:
            if k == 1:
                davies_scores.append(np.inf)
                continue
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X)
            try:
                score = davies_bouldin_score(X, labels)
            except:
                score = np.inf
            davies_scores.append(score)

        davies_k = self.config.n_clusters_range[np.argmin(davies_scores)] if davies_scores else 3
        methods_results['davies'] = {
            'scores': davies_scores,
            'recommended_k': davies_k,
            'all_scores': dict(zip(self.config.n_clusters_range, davies_scores))
        }

        # 5. Gap Statistic (简化版)
        print("📈 计算Gap Statistic...")
        gap_scores = []
        for k in self.config.n_clusters_range:
            if k == 1:
                gap_scores.append(0)
                continue

            try:
                # 生成参考分布
                reference_inertias = []
                for _ in range(3):  # 3次Bootstrap
                    # 生成均匀分布参考数据
                    reference_min = X.min(axis=0)
                    reference_max = X.max(axis=0)
                    reference_data = np.random.uniform(reference_min, reference_max, size=X.shape)

                    kmeans_ref = KMeans(n_clusters=k, random_state=42, n_init=3)
                    kmeans_ref.fit(reference_data)
                    reference_inertias.append(kmeans_ref.inertia_)

                # 计算原始数据inertia
                kmeans_orig = KMeans(n_clusters=k, random_state=42, n_init=10)
                kmeans_orig.fit(X)
                orig_inertia = kmeans_orig.inertia_

                # 计算Gap Statistic
                gap = np.log(np.mean(reference_inertias)) - np.log(orig_inertia)
                gap_scores.append(gap)
            except:
                gap_scores.append(0)

        gap_k = self.config.n_clusters_range[np.argmax(gap_scores)] if gap_scores else 3
        methods_results['gap'] = {
            'scores': gap_scores,
            'recommended_k': gap_k,
            'all_scores': dict(zip(self.config.n_clusters_range, gap_scores))
        }

        # 综合推荐
        recommended_ks = [
            methods_results['elbow']['recommended_k'],
            methods_results['silhouette']['recommended_k'],
            methods_results['calinski']['recommended_k'],
            methods_results['davies']['recommended_k'],
            methods_results['gap']['recommended_k']
        ]

        # 选择众数，如果没有众数则选择中位数
        try:
            from scipy import stats
            mode_result = stats.mode(recommended_ks)
            if mode_result.count[0] > 1:
                optimal_k = int(mode_result.mode[0])
            else:
                optimal_k = int(np.median(recommended_ks))
        except:
            optimal_k = 3  # 默认值

        optimal_k = min(max(optimal_k, 2), 7)  # 限制在2-7之间

        print(f"\n📊 各方法推荐聚类数:")
        for method, result in methods_results.items():
            print(f"  {method}: {result['recommended_k']}个")
        print(f"✅ 综合推荐聚类数: {optimal_k}个")

        return {
            'optimal_k': optimal_k,
            'methods_results': methods_results,
            'recommendations': {
                'elbow': methods_results['elbow']['recommended_k'],
                'silhouette': methods_results['silhouette']['recommended_k'],
                'calinski': methods_results['calinski']['recommended_k'],
                'davies': methods_results['davies']['recommended_k'],
                'gap': methods_results['gap']['recommended_k']
            }
        }

    def run_clustering_analysis(self, X: np.ndarray, n_clusters: int = 3) -> Dict[str, Any]:
        """运行多种聚类算法"""
        print("\n" + "=" * 60)
        print(f"🚀 运行聚类分析 (n_clusters={n_clusters})")
        print("=" * 60)

        # 算法映射
        algorithm_map = {
            'kmeans': KMeansClusterer(),
            'hierarchical': HierarchicalClusterer(),
            'dbscan': DBSCANClusterer(),
            'gmm': GMMClusterer(),
            'spectral': SpectralClusterer(),
        }

        # 根据可用性添加额外算法
        if SKLEARN_EXTRA_AVAILABLE:
            algorithm_map['kmedoids'] = KMedoidsClusterer()

        results = {}

        for algo_name in self.config.clustering_algorithms:
            if algo_name not in algorithm_map:
                print(f"⚠️ 算法 {algo_name} 未实现或不可用，跳过")
                continue

            print(f"\n🔧 运行{algo_name.upper()}聚类...")
            clusterer = algorithm_map[algo_name]

            try:
                # DBSCAN需要特殊处理
                if algo_name == 'dbscan':
                    # 自动调整eps参数
                    eps = 0.3 * np.std(X)
                    clusterer.fit(X, eps=eps, min_samples=2)
                else:
                    clusterer.fit(X, n_clusters=n_clusters)

                # 评估
                metrics = clusterer.evaluate(X)

                results[algo_name] = {
                    'clusterer': clusterer,
                    'labels': clusterer.labels,
                    'metrics': metrics,
                    'centers': clusterer.centers if hasattr(clusterer, 'centers') else None
                }

                print(f"  聚类结果: {np.unique(clusterer.labels)}")
                print(f"  评估指标: Silhouette={metrics.get('silhouette', 'N/A'):.3f}, "
                      f"Calinski-Harabasz={metrics.get('calinski_harabasz', 'N/A'):.1f}")

            except Exception as e:
                print(f"❌ {algo_name}聚类失败: {e}")
                results[algo_name] = {
                    'clusterer': None,
                    'labels': None,
                    'metrics': {},
                    'error': str(e)
                }

        self.results = results
        return results

    def compare_clustering_results(self) -> pd.DataFrame:
        """比较不同聚类算法的结果"""
        if not self.results:
            raise ValueError("请先运行聚类分析")

        comparison_data = []

        for algo_name, result in self.results.items():
            if result['clusterer'] is None:
                continue

            metrics = result['metrics']
            row = {
                'Algorithm': algo_name.replace('_', ' ').title(),
                'Silhouette': metrics.get('silhouette', np.nan),
                'Calinski-Harabasz': metrics.get('calinski_harabasz', np.nan),
                'Davies-Bouldin': metrics.get('davies_bouldin', np.nan)
            }
            comparison_data.append(row)

        if not comparison_data:
            return pd.DataFrame()

        df_comparison = pd.DataFrame(comparison_data)
        # 仅对有效的Silhouette分数进行排序
        valid_scores = df_comparison['Silhouette'].notna()
        if valid_scores.any():
            df_comparison.loc[valid_scores, 'Rank'] = df_comparison.loc[valid_scores, 'Silhouette'].rank(
                ascending=False, method='dense')
            df_comparison = df_comparison.sort_values('Rank')
        else:
            df_comparison['Rank'] = range(1, len(df_comparison) + 1)

        return df_comparison

    def get_best_clustering_result(self) -> Tuple[str, np.ndarray]:
        """获取最佳聚类结果"""
        if not self.results:
            raise ValueError("没有可用的聚类结果")

        # 首先尝试通过比较获取最佳结果
        try:
            comparison_df = self.compare_clustering_results()
            if not comparison_df.empty:
                best_algo = comparison_df.iloc[0]['Algorithm'].lower().replace(' ', '_')
                if best_algo in self.results and self.results[best_algo]['labels'] is not None:
                    labels = self.results[best_algo]['labels']
                    return best_algo, labels
        except:
            pass

        # 如果没有找到，使用第一个成功的结果
        for algo_name, result in self.results.items():
            if result['clusterer'] is not None and result['labels'] is not None:
                return algo_name, result['labels']

        # 如果都没有成功的结果，使用K-Means作为后备
        print("⚠️ 所有聚类算法都失败了，使用K-Means作为后备")
        kmeans = KMeansClusterer()
        kmeans.fit(self.data.values, n_clusters=3)
        return 'kmeans', kmeans.labels


# ==================== Windows可视化器 ====================
class WindowsVisualizer:
    """Windows系统聚类可视化类"""

    def __init__(self, config: ExperimentConfig):
        self.config = config

        # 设置中文显示
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
        plt.rcParams['axes.unicode_minus'] = False

        # 创建保存目录
        os.makedirs(self.config.figures_dir, exist_ok=True)

    def plot_optimal_clusters(self, X: np.ndarray, optimal_clusters_result: Dict[str, Any],
                              city_names: List[str] = None):
        """绘制最优聚类数量确定图"""
        print("\n📊 绘制最优聚类数量确定图...")

        methods_results = optimal_clusters_result['methods_results']
        method_names = list(methods_results.keys())

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()

        # 方法名称汉化
        method_display_names = {
            'elbow': '肘部法则 (SSE)',
            'silhouette': '轮廓系数',
            'calinski': 'Calinski指数',
            'davies': 'Davies指数',
            'gap': '间隙统计量'
        }

        for idx, method_key in enumerate(method_names):
            if idx >= len(axes):
                break

            ax = axes[idx]
            if method_key not in methods_results:
                ax.axis('off')
                continue

            method_result = methods_results[method_key]
            k_range = list(self.config.n_clusters_range)
            scores = method_result['scores']
            recommended_k = method_result['recommended_k']

            # 确保长度一致
            min_len = min(len(k_range), len(scores))
            k_range_adjusted = k_range[:min_len]
            scores_adjusted = scores[:min_len]

            if len(k_range_adjusted) == 0 or len(scores_adjusted) == 0:
                ax.text(0.5, 0.5, '无有效数据', ha='center', va='center',
                        transform=ax.transAxes, fontsize=12)
                ax.set_title(method_display_names.get(method_key, method_key))
                continue

            # 绘制曲线
            ax.plot(k_range_adjusted, scores_adjusted, 'bo-', linewidth=2, markersize=8)

            # 标记最优值
            if method_key == 'davies':
                best_idx = np.argmin(scores_adjusted) if len(scores_adjusted) > 0 else 0
            else:
                best_idx = np.argmax(scores_adjusted) if len(scores_adjusted) > 0 else 0

            ax.plot(k_range_adjusted[best_idx], scores_adjusted[best_idx], 'r*', markersize=15)

            # 推荐聚类数竖线
            if recommended_k in k_range_adjusted:
                ax.axvline(x=recommended_k, color='r', linestyle='--', alpha=0.7)

            ax.set_xlabel('聚类数量', fontsize=12)
            if method_key == 'davies':
                ax.set_ylabel('指数值（越小越好）', fontsize=12)
            else:
                ax.set_ylabel('得分', fontsize=12)

            ax.set_title(f'{method_display_names.get(method_key, method_key)}\n推荐: {recommended_k} 个',
                         fontsize=13, fontweight='bold')
            ax.grid(True, alpha=0.3)

        # 综合推荐图
        ax = axes[-1]
        recommendations = optimal_clusters_result['recommendations']
        methods = list(recommendations.keys())
        methods_cn = [method_display_names.get(m, m) for m in methods]
        values = list(recommendations.values())

        colors = plt.cm.Set3(np.linspace(0, 1, len(methods)))
        bars = ax.bar(methods_cn, values, color=colors, alpha=0.8)

        ax.set_xlabel('方法', fontsize=12)
        ax.set_ylabel('推荐聚类数量', fontsize=12)
        ax.set_title(f'各方法推荐\n最优聚类数: {optimal_clusters_result["optimal_k"]} 个',
                     fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')

        # 添加数值标签
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                    str(val), ha='center', va='bottom', fontweight='bold')

        plt.suptitle('最优聚类数量确定', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()

        save_path = os.path.join(self.config.figures_dir, 'optimal_clusters_determination.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ 最优聚类数量图已保存: {save_path}")
        return fig

    def plot_clustering_results_2d(self, X: np.ndarray, labels_dict: Dict[str, np.ndarray],
                                   city_names: List[str]):
        """2D聚类结果可视化"""
        print("\n📊 绘制2D聚类结果...")

        valid_algorithms = {k: v for k, v in labels_dict.items() if v is not None}
        algorithm_names = list(valid_algorithms.keys())

        if not algorithm_names:
            print("⚠️ 没有可用的聚类结果用于可视化")
            return None

        n_algorithms = len(algorithm_names)
        n_cols = min(3, n_algorithms)
        n_rows = (n_algorithms + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
        if n_algorithms == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        # PCA降维
        if X.shape[1] > 2:
            pca_2d = PCA(n_components=2)
            X_2d = pca_2d.fit_transform(X)
            print(f"📊 使用PCA降维到2D，解释方差: {pca_2d.explained_variance_ratio_.sum():.2%}")
        else:
            X_2d = X

        # 算法名称汉化
        algo_cn_names = {
            'kmeans': 'K均值聚类',
            'hierarchical': '层次聚类',
            'dbscan': 'DBSCAN聚类',
            'spectral': '谱聚类',
            'gmm': '高斯混合模型',
            'kmedoids': 'K中心点聚类'
        }

        for idx, algo_name in enumerate(algorithm_names):
            if idx >= len(axes):
                break

            ax = axes[idx]
            labels = valid_algorithms[algo_name]

            unique_labels = np.unique(labels)
            n_clusters = len(unique_labels)
            colors = plt.cm.tab20(np.linspace(0, 1, n_clusters))

            for cluster_idx, label in enumerate(unique_labels):
                mask = labels == label
                ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                           color=colors[cluster_idx], s=100, alpha=0.7,
                           edgecolors='w', linewidth=1, label=f'类别 {label}')

            # 添加城市标签
            for i, city in enumerate(city_names):
                if i < len(X_2d):
                    ax.text(X_2d[i, 0], X_2d[i, 1], city, fontsize=9,
                            ha='center', va='center', fontweight='bold')

            # 坐标轴标签
            if X.shape[1] > 2:
                ax.set_xlabel('主成分1 (PC1)', fontsize=11)
                ax.set_ylabel('主成分2 (PC2)', fontsize=11)
            else:
                ax.set_xlabel('特征1', fontsize=11)
                ax.set_ylabel('特征2', fontsize=11)

            algo_cn = algo_cn_names.get(algo_name, algo_name.replace('_', ' ').title())
            ax.set_title(f'{algo_cn}\n({n_clusters} 个类别)',
                         fontsize=13, fontweight='bold')
            ax.grid(True, alpha=0.3)

            if n_clusters <= 10:
                ax.legend(loc='upper right', fontsize=9, bbox_to_anchor=(1.15, 1))

        # 隐藏多余子图
        for idx in range(len(algorithm_names), len(axes)):
            axes[idx].axis('off')

        plt.suptitle('聚类结果对比（2D投影）',
                     fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()

        save_path = os.path.join(self.config.figures_dir, 'clustering_results_2d.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ 2D聚类结果图已保存: {save_path}")
        return fig

    def plot_clustering_results_3d(self, X: np.ndarray, best_labels: np.ndarray,
                                   city_names: List[str], algorithm_name: str):
        """3D聚类结果可视化"""
        # 算法名称汉化
        algo_cn_names = {
            'kmeans': 'K均值聚类',
            'hierarchical': '层次聚类',
            'dbscan': 'DBSCAN聚类',
            'spectral': '谱聚类',
            'gmm': '高斯混合模型',
            'kmedoids': 'K中心点聚类'
        }
        algo_cn = algo_cn_names.get(algorithm_name, algorithm_name.replace('_', ' ').title())
        print(f"\n📊 绘制3D聚类结果 ({algo_cn})...")

        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')

        # PCA降维
        if X.shape[1] > 3:
            pca_3d = PCA(n_components=3)
            X_3d = pca_3d.fit_transform(X)
            print(f"📊 使用PCA降维到3D，解释方差: {pca_3d.explained_variance_ratio_.sum():.2%}")
        else:
            X_3d = X
            if X_3d.shape[1] < 3:
                padding = np.zeros((X_3d.shape[0], 3 - X_3d.shape[1]))
                X_3d = np.hstack([X_3d, padding])

        unique_labels = np.unique(best_labels)
        colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))

        for cluster_idx, label in enumerate(unique_labels):
            mask = best_labels == label
            ax.scatter(X_3d[mask, 0], X_3d[mask, 1], X_3d[mask, 2],
                       color=colors[cluster_idx], s=150, alpha=0.8,
                       edgecolors='w', linewidth=1.5, depthshade=True,
                       label=f'类别 {label}')

        # 添加城市标签
        for i, city in enumerate(city_names):
            if i < len(X_3d):
                ax.text(X_3d[i, 0], X_3d[i, 1], X_3d[i, 2], city,
                        fontsize=10, fontweight='bold', alpha=0.9)

        # 坐标轴标签
        if X.shape[1] > 3:
            ax.set_xlabel('主成分1 (PC1)', fontsize=12, labelpad=10)
            ax.set_ylabel('主成分2 (PC2)', fontsize=12, labelpad=10)
            ax.set_zlabel('主成分3 (PC3)', fontsize=12, labelpad=10)
        else:
            ax.set_xlabel('特征1', fontsize=12, labelpad=10)
            ax.set_ylabel('特征2', fontsize=12, labelpad=10)
            ax.set_zlabel('特征3', fontsize=12, labelpad=10)

        ax.set_title(f'3D聚类可视化 - {algo_cn}\n{len(unique_labels)} 个类别',
                     fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='upper left', fontsize=10)
        ax.view_init(elev=20, azim=45)

        plt.tight_layout()
        save_path = os.path.join(self.config.figures_dir, f'clustering_3d_{algorithm_name}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ 3D聚类图已保存: {save_path}")
        return fig

    def plot_dendrogram(self, X: np.ndarray, city_names: List[str], method: str = 'ward'):
        """绘制层次聚类树状图"""
        print(f"\n📊 绘制层次聚类树状图 (方法={method})...")

        if len(city_names) > 20:
            print(f"⚠️ 城市数量过多 ({len(city_names)})，树状图可能难以阅读")

        # 计算链接矩阵
        try:
            linked = linkage(X, method=method, metric='euclidean')
        except Exception as e:
            print(f"❌ 无法计算链接矩阵: {e}")
            return None

        fig, ax = plt.subplots(figsize=(12, 8))
        dendrogram(linked,
                   orientation='top',
                   labels=city_names,
                   distance_sort='descending',
                   show_leaf_counts=True,
                   ax=ax)

        ax.set_xlabel('城市', fontsize=12, fontweight='bold')
        ax.set_ylabel('距离', fontsize=12, fontweight='bold')
        ax.set_title(f'层次聚类树状图 ({method})',
                     fontsize=14, fontweight='bold', pad=20)

        # 添加聚类数水平线
        for n_clusters in [2, 3, 4, 5]:
            if len(linked) >= n_clusters:
                max_dist = linked[-n_clusters, 2]
                ax.axhline(y=max_dist, color='r', linestyle='--', alpha=0.5,
                           label=f'{n_clusters} 个类别')

        if len(linked) >= 2:
            ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3, axis='y')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()

        save_path = os.path.join(self.config.figures_dir, f'dendrogram_{method}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ 树状图已保存: {save_path}")
        return fig


# ==================== 判别分析管理器 ====================
class DiscriminantAnalysisManager:
    """判别分析管理器"""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.models = {}
        self.results = pd.DataFrame()

    def prepare_data(self, X: np.ndarray, y: np.ndarray) -> Tuple:
        """准备分类数据"""
        # 检查类别数量
        unique_classes = np.unique(y)
        if len(unique_classes) < 2:
            raise ValueError(f"需要至少2个类别进行判别分析，当前只有 {len(unique_classes)} 个类别")

        # 检查每个类别的样本数
        class_counts = {cls: np.sum(y == cls) for cls in unique_classes}
        print(f"📊 类别分布: {class_counts}")

        # 如果样本太少，可能需要调整
        min_samples = 2
        small_classes = [cls for cls, count in class_counts.items() if count < min_samples]

        if small_classes:
            print(f"⚠️ 以下类别样本过少: {small_classes}")
            # 合并小样本类别到最近的类别
            largest_class = max(class_counts, key=class_counts.get)
            for cls in small_classes:
                y[y == cls] = largest_class
            print(f"⚠️ 已将小样本类别合并到类别 {largest_class}")

        # 重新检查类别数量
        unique_classes = np.unique(y)
        if len(unique_classes) < 2:
            raise ValueError(f"合并后仍然只有 {len(unique_classes)} 个类别，无法进行分类")

        # 划分训练集和测试集
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=self.config.test_size,
                stratify=y, random_state=self.config.random_state
            )
        except ValueError:
            # 如果无法分层抽样，使用普通抽样
            print("⚠️ 无法进行分层抽样，使用普通抽样")
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=self.config.test_size,
                random_state=self.config.random_state
            )

        print(f"📊 数据划分: 训练集={X_train.shape[0]}, 测试集={X_test.shape[0]}")
        print(f"📊 训练集类别分布: {pd.Series(y_train).value_counts().to_dict()}")

        return X_train, X_test, y_train, y_test

    def train_models(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Any]:
        """训练多种判别模型"""
        print("\n" + "=" * 60)
        print("🧠 训练判别分析模型")
        print("=" * 60)

        models = {
            'LDA': LinearDiscriminantAnalysis(),
            'QDA': QuadraticDiscriminantAnalysis(),
            'Logistic': LogisticRegression(max_iter=1000, random_state=self.config.random_state),
            'RandomForest': RandomForestClassifier(n_estimators=100, random_state=self.config.random_state),
            'SVM': SVC(kernel='rbf', probability=True, random_state=self.config.random_state)
        }

        trained_models = {}
        n_classes = len(np.unique(y_train))

        for name, model in models.items():
            print(f"\n🔧 训练{name}...")
            try:
                if name == 'QDA' and n_classes > 10:
                    print(f"  ⚠️ 类别数量太多({n_classes})，QDA可能效果不佳")

                model.fit(X_train, y_train)
                trained_models[name] = model
                print(f"  ✅ {name}训练完成")
            except Exception as e:
                print(f"  ❌ {name}训练失败: {e}")
                trained_models[name] = None

        self.models = trained_models
        return trained_models

    def evaluate_models(self, X_train: np.ndarray, y_train: np.ndarray,
                        X_test: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
        """评估模型性能"""
        if not self.models:
            raise ValueError("请先训练模型")

        evaluation_results = []

        for name, model in self.models.items():
            if model is None:
                continue

            print(f"\n📊 评估{name}...")

            # 训练集性能
            y_train_pred = model.predict(X_train)
            y_train_prob = model.predict_proba(X_train) if hasattr(model, 'predict_proba') else None

            # 测试集性能
            y_test_pred = model.predict(X_test)
            y_test_prob = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None

            # 计算指标
            metrics = {
                'Model': name,
                'Train Accuracy': accuracy_score(y_train, y_train_pred),
                'Test Accuracy': accuracy_score(y_test, y_test_pred),
                'Test Precision': precision_score(y_test, y_test_pred, average='weighted', zero_division=0),
                'Test Recall': recall_score(y_test, y_test_pred, average='weighted', zero_division=0),
                'Test F1': f1_score(y_test, y_test_pred, average='weighted', zero_division=0)
            }

            # 计算ROC AUC
            if y_test_prob is not None:
                n_classes = len(np.unique(y_test))
                if n_classes == 2:
                    try:
                        metrics['Test ROC AUC'] = roc_auc_score(y_test, y_test_prob[:, 1])
                    except:
                        metrics['Test ROC AUC'] = np.nan
                else:
                    try:
                        metrics['Test ROC AUC'] = roc_auc_score(y_test, y_test_prob, multi_class='ovr')
                    except:
                        metrics['Test ROC AUC'] = np.nan
            else:
                metrics['Test ROC AUC'] = np.nan

            # 交叉验证
            try:
                cv_scores = cross_val_score(model, X_train, y_train,
                                            cv=min(self.config.cv_folds, len(np.unique(y_train))),
                                            scoring='accuracy')
                metrics['CV Mean Accuracy'] = cv_scores.mean()
                metrics['CV Std Accuracy'] = cv_scores.std()
            except Exception as e:
                metrics['CV Mean Accuracy'] = np.nan
                metrics['CV Std Accuracy'] = np.nan

            evaluation_results.append(metrics)

            print(f"  测试集准确率: {metrics['Test Accuracy']:.3f}")

        # 创建比较DataFrame
        if not evaluation_results:
            print("⚠️ 没有模型评估结果")
            return pd.DataFrame()

        df_results = pd.DataFrame(evaluation_results)

        # 按测试准确率排序
        df_results = df_results.sort_values('Test Accuracy', ascending=False)
        df_results['Rank'] = range(1, len(df_results) + 1)

        print(f"\n📊 模型性能比较:")
        print(df_results.to_string(index=False))

        self.results = df_results
        return df_results

    def get_best_model(self) -> Tuple[str, Any]:
        """获取最佳模型"""
        if self.results.empty:
            # 尝试从训练好的模型中获取
            for name, model in self.models.items():
                if model is not None:
                    return name, model
            raise ValueError("没有可用的模型")

        best_model_name = self.results.iloc[0]['Model']
        best_model = self.models.get(best_model_name)

        if best_model is None:
            # 如果最佳模型不存在，返回第一个有效的模型
            for name, model in self.models.items():
                if model is not None:
                    return name, model

        return best_model_name, best_model

    def get_feature_importance(self, model, feature_names: List[str]) -> pd.DataFrame:
        """获取特征重要性"""
        importance = None

        if hasattr(model, 'coef_'):
            # LDA, Logistic Regression
            if len(model.coef_.shape) == 1:
                importance = np.abs(model.coef_)
            else:
                importance = np.abs(model.coef_).mean(axis=0)

        elif hasattr(model, 'feature_importances_'):
            # Random Forest
            importance = model.feature_importances_

        if importance is not None and len(importance) == len(feature_names):
            df_importance = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importance
            })
            df_importance = df_importance.sort_values('Importance', ascending=False)
            return df_importance

        return None


# ==================== Windows分类可视化器 ====================
class WindowsClassificationVisualizer:
    """Windows系统分类结果可视化类"""

    def __init__(self, config: ExperimentConfig):
        self.config = config

        # 设置中文显示
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
        plt.rcParams['axes.unicode_minus'] = False

    def plot_model_comparison(self, results_df: pd.DataFrame):
        """绘制模型性能比较图"""
        print("\n📊 绘制模型性能比较图...")

        if results_df.empty:
            print("⚠️ 没有评估结果可供可视化")
            return None

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()

        metrics_to_plot = [
            ('Test Accuracy', '测试准确率'),
            ('Test F1', '测试F1分数'),
            ('Test ROC AUC', '测试ROC AUC'),
            ('CV Mean Accuracy', '交叉验证准确率')
        ]

        models = results_df['Model'].values
        colors = plt.cm.Set3(np.linspace(0, 1, len(models)))

        for idx, (metric, title) in enumerate(metrics_to_plot):
            if idx >= len(axes):
                break

            ax = axes[idx]

            if metric not in results_df.columns:
                ax.text(0.5, 0.5, f'{metric} 数据不可用',
                        ha='center', va='center', transform=ax.transAxes)
                ax.set_title(title, fontsize=13, fontweight='bold')
                ax.axis('off')
                continue

            values = results_df[metric].values

            bars = ax.bar(models, values, color=colors, alpha=0.8, edgecolor='black')

            ax.set_xlabel('模型', fontsize=12)
            ax.set_ylabel(metric, fontsize=12)
            ax.set_title(f'{title}比较', fontsize=13, fontweight='bold')

            # 设置Y轴范围
            if len(values) > 0:
                y_max = max(values) * 1.1 if max(values) > 0 else 1
                ax.set_ylim([0, y_max])

            ax.grid(True, alpha=0.3, axis='y')

            # 添加数值标签
            for bar, val in zip(bars, values):
                if not np.isnan(val):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width() / 2, height + 0.01,
                            f'{val:.3f}', ha='center', va='bottom', fontsize=10)

            plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

        plt.suptitle('判别分析模型性能比较', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()

        save_path = os.path.join(self.config.figures_dir, 'model_comparison.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ 模型比较图已保存: {save_path}")
        return fig


# ==================== 主函数 ====================
def run_experiment3():
    """运行实验3：聚类与分类分析"""
    print("=" * 70)
    print("🚀 实验3：粤港澳大湾区数据要素流动聚类与分类分析")
    print("=" * 70)

    # 初始化配置
    config = ExperimentConfig()

    # 1. 加载数据
    print("\n" + "=" * 60)
    print("📥 步骤1：数据加载")
    print("=" * 60)

    clustering_manager = ClusteringManager(config)
    data_df = clustering_manager.load_data()
    city_names = data_df.index.tolist()
    X = data_df.values
    feature_names = data_df.columns.tolist()

    print(f"📊 城市数量: {len(city_names)}")
    print(f"📊 特征维度: {X.shape}")
    print(f"📊 城市列表: {city_names}")

    # 2. 确定最优聚类数量
    print("\n" + "=" * 60)
    print("🔍 步骤2：确定最优聚类数量")
    print("=" * 60)

    optimal_result = clustering_manager.determine_optimal_clusters(X)
    optimal_k = optimal_result['optimal_k']

    # 3. 运行聚类分析
    print("\n" + "=" * 60)
    print("🔧 步骤3：运行聚类分析")
    print("=" * 60)

    clustering_results = clustering_manager.run_clustering_analysis(X, n_clusters=optimal_k)

    # 收集所有标签用于可视化
    labels_dict = {}
    for algo_name, result in clustering_results.items():
        if result['labels'] is not None:
            labels_dict[algo_name] = result['labels']

    # 4. 可视化聚类结果
    print("\n" + "=" * 60)
    print("🎨 步骤4：可视化聚类结果")
    print("=" * 60)

    visualizer = WindowsVisualizer(config)

    # 绘制最优聚类数量确定图
    visualizer.plot_optimal_clusters(X, optimal_result, city_names)

    # 绘制2D聚类结果
    if labels_dict:
        visualizer.plot_clustering_results_2d(X, labels_dict, city_names)

        # 获取最佳聚类结果并绘制3D图
        best_algo, best_labels = clustering_manager.get_best_clustering_result()
        visualizer.plot_clustering_results_3d(X, best_labels, city_names, best_algo)

        # 绘制层次聚类树状图
        visualizer.plot_dendrogram(X, city_names, method='ward')

        # 保存聚类结果
        cluster_assignment = pd.DataFrame({
            '城市': city_names,
            '聚类标签': best_labels,
            '聚类算法': best_algo
        })

        cluster_save_path = os.path.join(config.intermediate_dir, 'cluster_assignments.csv')
        cluster_assignment.to_csv(cluster_save_path, index=False, encoding='utf-8-sig')
        print(f"✅ 聚类分配结果已保存: {cluster_save_path}")

    # 5. 判别分析
    print("\n" + "=" * 60)
    print("🧠 步骤5：判别分析")
    print("=" * 60)

    if 'best_labels' not in locals():
        print("⚠️ 无法获取聚类标签，跳过判别分析")
        # 尝试使用K-Means的结果
        kmeans = KMeansClusterer()
        kmeans.fit(X, n_clusters=optimal_k)
        best_labels = kmeans.labels
        best_algo = 'kmeans'

    # 准备分类数据
    da_manager = DiscriminantAnalysisManager(config)

    try:
        X_train, X_test, y_train, y_test = da_manager.prepare_data(X, best_labels)

        # 训练模型
        trained_models = da_manager.train_models(X_train, y_train)

        # 评估模型
        evaluation_results = da_manager.evaluate_models(X_train, y_train, X_test, y_test)

        # 保存评估结果
        if not evaluation_results.empty:
            eval_save_path = os.path.join(config.intermediate_dir, 'discriminant_analysis_results.csv')
            evaluation_results.to_csv(eval_save_path, index=False, encoding='utf-8-sig')
            print(f"✅ 判别分析结果已保存: {eval_save_path}")

            # 获取最佳模型
            best_model_name, best_model = da_manager.get_best_model()
            print(f"✅ 最佳模型: {best_model_name}")

            # 6. 可视化判别分析结果
            print("\n" + "=" * 60)
            print("🎨 步骤6：可视化判别分析结果")
            print("=" * 60)

            classification_viz = WindowsClassificationVisualizer(config)

            # 绘制模型比较图
            classification_viz.plot_model_comparison(evaluation_results)

            # 绘制特征重要性
            if best_model is not None:
                importance_df = da_manager.get_feature_importance(best_model, feature_names)
                if importance_df is not None:
                    # 保存特征重要性
                    importance_path = os.path.join(config.intermediate_dir,
                                                   f'feature_importance_{best_model_name.lower()}.csv')
                    importance_df.to_csv(importance_path, index=False, encoding='utf-8-sig')
                    print(f"✅ 特征重要性已保存: {importance_path}")
        else:
            print("⚠️ 判别分析没有产生有效结果")

    except Exception as e:
        print(f"❌ 判别分析失败: {e}")
        import traceback
        traceback.print_exc()

    # 7. 生成综合报告
    print("\n" + "=" * 60)
    print("📋 步骤7：生成综合报告")
    print("=" * 60)

    generate_final_report(config, clustering_manager, da_manager, optimal_k, best_algo)

    print("\n" + "=" * 70)
    print("🎉 实验3：聚类与分类分析完成！")
    print("=" * 70)

    return {
        'config': config,
        'clustering_manager': clustering_manager,
        'discriminant_manager': da_manager,
        'optimal_k': optimal_k,
        'best_labels': best_labels if 'best_labels' in locals() else None,
        'best_algo': best_algo if 'best_algo' in locals() else None
    }


def generate_final_report(config: ExperimentConfig,
                          clustering_manager: ClusteringManager,
                          discriminant_manager: DiscriminantAnalysisManager,
                          optimal_k: int,
                          best_algo: str = None):
    """生成综合报告"""

    report_data = {
        "实验信息": {
            "实验名称": "粤港澳大湾区数据要素流动聚类与分类分析",
            "完成时间": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "数据维度": clustering_manager.data.shape if hasattr(clustering_manager, 'data') else "N/A",
            "最优聚类数": optimal_k,
            "最佳聚类算法": best_algo if best_algo else "N/A"
        },
        "聚类分析结果": {},
        "判别分析结果": {},
        "文件输出": {
            "可视化文件": [],
            "数据文件": []
        }
    }

    # 收集聚类结果
    if hasattr(clustering_manager, 'results'):
        for algo_name, result in clustering_manager.results.items():
            if result['clusterer'] is not None:
                report_data["聚类分析结果"][algo_name] = {
                    "聚类数": len(np.unique(result['labels'])) if result['labels'] is not None else 0,
                    "轮廓系数": f"{result['metrics'].get('silhouette', 'N/A'):.3f}" if result['metrics'].get('silhouette') is not None else "N/A"
                }

    # 收集判别分析结果
    if hasattr(discriminant_manager, 'results') and not discriminant_manager.results.empty:
        best_model = discriminant_manager.results.iloc[0]
        report_data["判别分析结果"] = {
            "最佳模型": best_model['Model'],
            "测试准确率": f"{best_model['Test Accuracy']:.3f}",
            "测试F1分数": f"{best_model['Test F1']:.3f}"
        }

    # 收集输出文件
    figures_dir = Path(config.figures_dir)
    intermediate_dir = Path(config.intermediate_dir)

    if figures_dir.exists():
        for fig_file in figures_dir.glob("*.png"):
            report_data["文件输出"]["可视化文件"].append(fig_file.name)

    if intermediate_dir.exists():
        for data_file in intermediate_dir.glob("*.csv"):
            report_data["文件输出"]["数据文件"].append(data_file.name)

    # 保存报告
    report_path = os.path.join(config.intermediate_dir, 'experiment3_report.json')
    with open(report_path, 'w', encoding='utf-8-sig') as f:
        json.dump(report_data, f, ensure_ascii=False, indent=2)

    print(f"✅ 综合报告已保存: {report_path}")

    # 打印报告摘要
    print("\n📋 实验3报告摘要:")
    print("-" * 50)
    print(f"📊 最优聚类数: {optimal_k}")
    if best_algo:
        print(f"📊 最佳聚类算法: {best_algo}")

    if report_data["聚类分析结果"]:
        print("📊 聚类算法表现:")
        for algo, metrics in report_data["聚类分析结果"].items():
            silhouette = metrics.get("轮廓系数", "N/A")
            print(f"  {algo}: 轮廓系数={silhouette}")

    if report_data.get("判别分析结果"):
        print("📊 判别分析结果:")
        for key, value in report_data["判别分析结果"].items():
            print(f"  {key}: {value}")

    print(f"📁 生成文件数: {len(report_data['文件输出']['可视化文件'])}个图片, "
          f"{len(report_data['文件输出']['数据文件'])}个数据文件")


# ==================== 执行实验 ====================
if __name__ == "__main__":
    print("🔍 检查依赖库...")

    # 检查必要库
    required_libraries = ['scikit-learn', 'pandas', 'numpy', 'matplotlib', 'scipy']
    missing_libs = []

    for lib in required_libraries:
        try:
            __import__(lib.replace('-', '_'))
        except ImportError:
            missing_libs.append(lib)

    if missing_libs:
        print(f"⚠️ 缺少以下必要库: {missing_libs}")
        print("📦 正在安装必要库...")

        import subprocess
        for lib in missing_libs:
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", lib, "-q"])
                print(f"✅ 成功安装 {lib}")
            except Exception as e:
                print(f"❌ 安装 {lib} 失败: {e}")

    # 检查可选库
    optional_libraries = ['scikit-learn-extra', 'fuzzy-c-means', 'networkx']
    for lib in optional_libraries:
        try:
            if lib == 'fuzzy-c-means':
                __import__('fcmeans')
            else:
                __import__(lib.replace('-', '_'))
        except ImportError:
            print(f"ℹ️  可选库 {lib} 未安装，部分功能可能受限")

    print("✅ 依赖库检查完成")

    # 运行实验3
    try:
        results = run_experiment3()
        print("\n" + "=" * 70)
        print("🎯 实验3完成总结:")
        print("=" * 70)
        print("✅ 已完成的分析:")
        print("  1. 最优聚类数量确定（5种方法）")
        print("  2. 多种聚类算法实现（K-Means、层次聚类、DBSCAN等）")
        print("  3. 聚类结果可视化（2D/3D、树状图）")
        print("  4. 判别分析（LDA、QDA、逻辑回归、随机森林等）")
        print("  5. 模型评估与可视化")
        print("\n📁 输出文件位于:")
        print(f"  可视化: {results['config'].figures_dir}")
        print(f"  数据文件: {results['config'].intermediate_dir}")
        print("\n💡 后续实验建议:")
        print("  - 实验4（空间计量）: 使用聚类结果作为空间异质性分析依据")
        print("  - 实验5（网络分析）: 基于聚类结果构建不同类别的网络")
        print("  - 政策建议: 根据城市聚类制定差异化发展策略")
        print("=" * 70)

    except Exception as e:
        print(f"❌ 实验3执行失败: {e}")
        import traceback
        traceback.print_exc()