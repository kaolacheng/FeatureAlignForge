import sys
import json
import zipfile
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from scipy import stats
import pickle
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QLabel, QSpinBox, QDoubleSpinBox, QComboBox,
    QCheckBox, QPushButton, QTextEdit, QTableWidget, QTableWidgetItem,
    QFileDialog, QMessageBox, QScrollArea, QFormLayout, QListWidget,
    QListWidgetItem, QSlider, QRadioButton, QButtonGroup
)
from PySide6.QtCore import Qt, QTimer,Signal
from PySide6.QtGui import QFont, QTextCursor, QColor, QPainter, QPen

import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import matplotlib.cm as cm
from mpl_toolkits.mplot3d import Axes3D


# ==================== 双滑块组件 ====================
class DoubleSlider(QWidget):
    """双滑块组件"""
    
    valuesChanged = Signal(int, int)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.flie_path = None
        self.min_value = 0
        self.max_value = 100
        self.small_value = 25
        self.large_value = 75
        
        self.dragging_small = False
        self.dragging_large = False
        
        self.setMinimumHeight(60)
        self.setMinimumWidth(200)
        self.setMouseTracking(True)
        
        self.label_small_spin = QSpinBox()
        self.label_small_spin.setMinimum(0)
        self.label_small_spin.setMaximum(100)
        self.label_small_spin.valueChanged.connect(self.change_minimun)
        
        self.label_large_spin = QSpinBox()
        self.label_large_spin.setMinimum(0)
        self.label_large_spin.setMaximum(100)
        self.label_large_spin.valueChanged.connect(self.change_maximun)
        
        layout = QHBoxLayout(self)
        layout.addWidget(self.label_small_spin)
        layout.addWidget(self.label_large_spin)
        
        self.setStyleSheet("""
            QLabel {
                font-size: 12px;
                color: #333;
            }
        """)
    
    def change_minimun(self):
        self.label_large_spin.setMinimum(self.label_small_spin.value())
        self.setValues(small_val=self.label_small_spin.value(), large_val=self.label_large_spin.value())
    
    def change_maximun(self):
        self.label_small_spin.setMaximum(self.label_large_spin.value())
        self.setValues(small_val=self.label_small_spin.value(), large_val=self.label_large_spin.value())

    def setRange(self, min_val: int, max_val: int):
        """设置范围"""
        self.min_value = min_val
        self.max_value = max_val
        
        self.small_value = max(min_val, min(self.small_value, max_val))
        self.large_value = max(min_val, min(self.large_value, max_val))
        
        if self.small_value > self.large_value:
            self.small_value = self.large_value
        
        self.label_small_spin.setMaximum(max_val)
        self.label_small_spin.setMinimum(min_val)
        self.label_large_spin.setMaximum(max_val)
        self.label_large_spin.setMinimum(min_val)

        self.updateLabels()
        self.update()
    
    def setValues(self, small_val: int, large_val: int):
        """设置两个滑块的值"""
        small_val = max(self.min_value, min(small_val, self.max_value))
        large_val = max(self.min_value, min(large_val, self.max_value))
        
        if small_val > large_val:
            small_val = large_val
        
        self.small_value = small_val
        self.large_value = large_val
        
        self.updateLabels()
        self.update()
        self.valuesChanged.emit(self.small_value, self.large_value)
    
    def getValues(self):
        """获取两个滑块的值"""
        return self.small_value, self.large_value
    
    def updateLabels(self):
        """更新标签显示"""
        self.label_small_spin.setValue(self.small_value)
        self.label_large_spin.setValue(self.large_value)
        
    def paintEvent(self, event):
        """绘制组件"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        width = self.width()
        height = self.height()
        
        track_y = height // 2 + 20
        track_height = 6
        track_margin = 20
        
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(200, 200, 200))
        painter.drawRoundedRect(
            track_margin, track_y - track_height // 2,
            width - 2 * track_margin, track_height,
            3, 3
        )
        
        painter.setBrush(QColor(100, 150, 250, 150))
        small_pos = self.valueToPos(self.small_value)
        large_pos = self.valueToPos(self.large_value)
        painter.drawRoundedRect(
            small_pos, track_y - track_height // 2,
            large_pos - small_pos, track_height,
            3, 3
        )
        
        painter.setBrush(QColor(100, 150, 250))
        painter.drawEllipse(small_pos - 5, track_y - 5, 10, 10)
        
        painter.setBrush(QColor(50, 100, 200))
        painter.drawEllipse(large_pos - 5, track_y - 5, 10, 10)
        
        painter.setPen(QPen(Qt.white, 2))
        painter.setFont(self.font())
        
        painter.drawText(small_pos - 10, track_y - 10, 20, 20, Qt.AlignCenter, str(self.small_value))
        painter.drawText(large_pos - 10, track_y - 10, 20, 20, Qt.AlignCenter, str(self.large_value))
    
    def valueToPos(self, value):
        """将值转换为屏幕位置"""
        track_margin = 20
        width = self.width() - 2 * track_margin
        
        if self.max_value == self.min_value:
            return track_margin
        
        ratio = (value - self.min_value) / (self.max_value - self.min_value)
        return track_margin + ratio * width
    
    def posToValue(self, pos):
        """将屏幕位置转换为值"""
        track_margin = 20
        width = self.width() - 2 * track_margin
        
        if width <= 0:
            return self.min_value
        
        ratio = (pos - track_margin) / width
        ratio = max(0, min(1, ratio))
        return int(self.min_value + ratio * (self.max_value - self.min_value))
    
    def mousePressEvent(self, event):
        """鼠标按下事件"""
        if event.button() == Qt.LeftButton:
            pos = event.position().x()
            small_pos = self.valueToPos(self.small_value)
            large_pos = self.valueToPos(self.large_value)
            
            if abs(pos - small_pos) <= 15:
                self.dragging_small = True
                return
            
            if abs(pos - large_pos) <= 20:
                self.dragging_large = True
                return
            
            if pos < small_pos:
                self.small_value = self.posToValue(pos)
                self.dragging_small = True
            elif pos > large_pos:
                self.large_value = self.posToValue(pos)
                self.dragging_large = True
            else:
                dist_to_small = abs(pos - small_pos)
                dist_to_large = abs(pos - large_pos)
                
                if dist_to_small < dist_to_large:
                    self.small_value = self.posToValue(pos)
                    self.dragging_small = True
                else:
                    self.large_value = self.posToValue(pos)
                    self.dragging_large = True
            
            self.updateLabels()
            self.update()
            self.valuesChanged.emit(self.small_value, self.large_value)
    
    def mouseMoveEvent(self, event):
        """鼠标移动事件"""
        if self.dragging_small or self.dragging_large:
            pos = event.position().x()
            new_value = self.posToValue(pos)
            
            if self.dragging_small:
                new_value = min(new_value, self.large_value)
                if new_value != self.small_value:
                    self.small_value = new_value
                    self.updateLabels()
                    self.update()
                    self.valuesChanged.emit(self.small_value, self.large_value)
            
            elif self.dragging_large:
                new_value = max(new_value, self.small_value)
                if new_value != self.large_value:
                    self.large_value = new_value
                    self.updateLabels()
                    self.update()
                    self.valuesChanged.emit(self.small_value, self.large_value)
    
    def mouseReleaseEvent(self, event):
        """鼠标释放事件"""
        if event.button() == Qt.LeftButton:
            self.dragging_small = False
            self.dragging_large = False
    
    def wheelEvent(self, event):
        """鼠标滚轮事件"""
        pos = event.position().x()
        small_pos = self.valueToPos(self.small_value)
        large_pos = self.valueToPos(self.large_value)
        
        delta = event.angleDelta().y()
        step = (self.max_value - self.min_value) // 100 or 1
        
        if abs(pos - small_pos) < abs(pos - large_pos):
            new_value = self.small_value + (1 if delta > 0 else -1) * step
            new_value = max(self.min_value, min(new_value, self.large_value))
            if new_value != self.small_value:
                self.small_value = new_value
                self.updateLabels()
                self.update()
                self.valuesChanged.emit(self.small_value, self.large_value)
        else:
            new_value = self.large_value + (1 if delta > 0 else -1) * step
            new_value = max(self.small_value, min(new_value, self.max_value))
            if new_value != self.large_value:
                self.large_value = new_value
                self.updateLabels()
                self.update()
                self.valuesChanged.emit(self.small_value, self.large_value)


# ==================== 数据字段信息 ====================
@dataclass
class DataField:
    """数据字段信息"""
    name: str
    data_type: str  # 'scalar', '1d_array', '2d_array'
    shape: tuple = None
    description: str = ""


# ==================== 数据分析器 ====================
class DataAnalyzer:
    """数据分析器"""
    
    @staticmethod
    def load_from_zip(zip_path: str) -> List[Dict]:
        """从zip文件加载数据，优先pickle，兼容json"""
        try:
            with zipfile.ZipFile(zip_path, 'r') as zipf:
                try:
                    with zipf.open('data.pkl') as f:
                        return pickle.load(f)
                except KeyError:
                    pass
                
                try:
                    with zipf.open('data.json') as f:
                        data_str = f.read().decode('utf-8', errors='ignore')
                        return json.loads(data_str)
                except KeyError:
                    raise FileNotFoundError("压缩包中未找到 data.pkl 或 data.json")
        except Exception as e:
            raise Exception(f"加载数据失败: {e}")
    
    @staticmethod
    def analyze_data_structure(data: List[Dict]) -> List[DataField]:
        """分析数据结构"""
        fields = []
        
        if len(data) < 2:
            return fields
        
        sample_data = data[1]
        
        for key, value in sample_data.items():
            if key == 'step':
                fields.append(DataField(key, 'scalar', description="训练步数"))
            elif key == 'time':
                fields.append(DataField(key, 'scalar', description="时间戳"))
            elif key == 'static_time':
                fields.append(DataField(key, 'scalar', description="静态时间"))
            elif isinstance(value, (int, float)):
                fields.append(DataField(key, 'scalar'))
            elif isinstance(value, list):
                if len(value) == 0:
                    continue
                if isinstance(value[0], (int, float)):
                    fields.append(DataField(key, '1d_array', shape=(len(value),)))
                elif isinstance(value[0], list):
                    if len(value[0]) == 0:
                        continue
                    if isinstance(value[0][0], (int, float)):
                        fields.append(DataField(key, '2d_array', 
                                               shape=(len(value), len(value[0]))))
        
        return fields
    
    @staticmethod
    def extract_data(data: List[Dict], field_name: str, 
                    mode: str = "slice",
                    slice_index: Optional[int] = None,
                    view_axis: Optional[int] = None,
                    stat_method: Optional[str] = None
                    ) -> np.ndarray:
        """提取指定字段的数据"""
        result = []
        
        for item in data[1:]:
            if field_name in item:
                value = item[field_name]
                
                if isinstance(value, (int, float)):
                    result.append(float(value))
                elif isinstance(value, list):
                    if isinstance(value[0], (int, float)):
                        try:
                            result.append([float(x) for x in value])
                        except (ValueError, TypeError):
                            result.append([0.0] * len(value))
                    else:
                        try:
                            arr = np.array(value, dtype=float)
                            
                            if mode == "slice":
                                if view_axis == 0:
                                    if slice_index is not None and slice_index < arr.shape[0]:
                                        result.append(arr[slice_index, :].tolist())
                                    else:
                                        default_index = 0 if slice_index is None else min(slice_index, arr.shape[0] - 1)
                                        result.append(arr[default_index, :].tolist())
                                elif view_axis == 1:
                                    if slice_index is not None and slice_index < arr.shape[1]:
                                        result.append(arr[:, slice_index].tolist())
                                    else:
                                        default_index = 0 if slice_index is None else min(slice_index, arr.shape[1] - 1)
                                        result.append(arr[:, default_index].tolist())
                                else:
                                    result.append(arr[0, :].tolist())
                                    
                            elif mode == "stat":
                                if stat_method and view_axis is not None:
                                    stat_result = DataAnalyzer.apply_stat_method(arr, stat_method, view_axis)
                                    result.append(stat_result.tolist())
                                else:
                                    result.append(arr.tolist())
                                    
                        except Exception as e:
                            print(f"数据转换错误: {e}")
                            result.append([[0.0] * len(value[0]) for _ in range(len(value))])
        
        return np.array(result)
    
    @staticmethod
    def apply_stat_method(arr: np.ndarray, method: str, axis: int) -> np.ndarray:
        """应用统计方法"""
        try:
            if method == "sum":
                return np.sum(arr, axis=axis)
            elif method == "mean":
                return np.mean(arr, axis=axis)
            elif method == "std":
                return np.std(arr, axis=axis)
            elif method == "var":
                return np.var(arr, axis=axis)
            elif method == "min":
                return np.min(arr, axis=axis)
            elif method == "max":
                return np.max(arr, axis=axis)
            elif method == "median":
                return np.median(arr, axis=axis)
            elif method == "percentile_25":
                return np.percentile(arr, 25, axis=axis)
            elif method == "percentile_75":
                return np.percentile(arr, 75, axis=axis)
            elif method == "skew":
                if axis == 0:
                    return np.array([stats.skew(arr[:, i]) for i in range(arr.shape[1])])
                else:
                    return np.array([stats.skew(arr[i, :]) for i in range(arr.shape[0])])
            elif method == "kurtosis":
                if axis == 0:
                    return np.array([stats.kurtosis(arr[:, i]) for i in range(arr.shape[1])])
                else:
                    return np.array([stats.kurtosis(arr[i, :]) for i in range(arr.shape[0])])
            elif method == "range":
                return np.ptp(arr, axis=axis)
            elif method == "iqr":
                q75 = np.percentile(arr, 75, axis=axis)
                q25 = np.percentile(arr, 25, axis=axis)
                return q75 - q25
            else:
                return arr
        except Exception as e:
            print(f"统计方法应用错误: {e}, 方法: {method}, 轴: {axis}")
            return arr
    
    @staticmethod
    def get_2d_array_at_step(data: List[Dict], field_name: str, step_index: int,
                            slice_index_range: Optional[int] = None, 
                            stat_method: Optional[str] = None) -> Optional[np.ndarray]:
        """获取指定步数的二维数组，支持多步统计"""
        if len(data) <= step_index + 1:
            return None
        
        if slice_index_range is None:
            steps_to_extract = 1
        else:
            steps_to_extract = min(slice_index_range, len(data) - step_index - 1)
        
        arrays = []
        for i in range(steps_to_extract):
            current_step = step_index + i
            if current_step + 1 >= len(data):
                break
                
            item = data[current_step + 1]
            if field_name in item:
                value = item[field_name]
                if isinstance(value, list) and len(value) > 0 and isinstance(value[0], list):
                    try:
                        arr = np.array(value, dtype=float)
                        arrays.append(arr)
                    except:
                        if arrays:
                            arr_shape = arrays[0].shape
                            arrays.append(np.zeros(arr_shape))
                        else:
                            return None
            else:
                if arrays:
                    arr_shape = arrays[0].shape
                    arrays.append(np.zeros(arr_shape))
                else:
                    return None
        
        if not arrays:
            return None
        
        if slice_index_range is None or steps_to_extract == 1:
            return arrays[0]
        
        try:
            stacked_array = np.stack(arrays, axis=0)
        except ValueError as e:
            print(f"无法堆叠数组，形状不一致: {e}")
            return None
        
        if stat_method is None:
            stat_method = "sum"
        
        result = DataAnalyzer.apply_stat_method_3d(stacked_array, stat_method, axis=0)
        
        return result

    @staticmethod
    def apply_stat_method_3d(arr: np.ndarray, method: str, axis: int) -> np.ndarray:
        """对三维数组应用统计方法"""
        try:
            if method == "sum":
                return np.sum(arr, axis=axis)
            elif method == "mean":
                return np.mean(arr, axis=axis)
            elif method == "std":
                return np.std(arr, axis=axis)
            elif method == "var":
                return np.var(arr, axis=axis)
            elif method == "min":
                return np.min(arr, axis=axis)
            elif method == "max":
                return np.max(arr, axis=axis)
            elif method == "median":
                return np.median(arr, axis=axis)
            elif method == "percentile_25":
                return np.percentile(arr, 25, axis=axis)
            elif method == "percentile_75":
                return np.percentile(arr, 75, axis=axis)
            elif method == "skew":
                from scipy import stats
                if axis == 0:
                    result = np.zeros(arr.shape[1:])
                    for i in range(arr.shape[1]):
                        for j in range(arr.shape[2]):
                            result[i, j] = stats.skew(arr[:, i, j])
                    return result
            elif method == "kurtosis":
                from scipy import stats
                if axis == 0:
                    result = np.zeros(arr.shape[1:])
                    for i in range(arr.shape[1]):
                        for j in range(arr.shape[2]):
                            result[i, j] = stats.kurtosis(arr[:, i, j])
                    return result
            elif method == "range":
                return np.ptp(arr, axis=axis)
            elif method == "iqr":
                q75 = np.percentile(arr, 75, axis=axis)
                q25 = np.percentile(arr, 25, axis=axis)
                return q75 - q25
            else:
                return arr[0] if arr.ndim == 3 else arr
        except Exception as e:
            print(f"三维数组统计方法应用错误: {e}, 方法: {method}, 轴: {axis}")
            return arr[0] if arr.ndim == 3 else arr


# ==================== 绘图画布 ====================
class PlotCanvas(FigureCanvas):
    """绘图画布"""
    
    def __init__(self, parent=None, width=8, height=6, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)
        
        self.fig.patch.set_facecolor('#f0f0f0')
        self.axes.set_facecolor('#ffffff')
        
        self.axes.text(0.5, 0.5, '加载数据后选择字段绘图', 
                      ha='center', va='center', transform=self.axes.transAxes,
                      fontsize=12, color='gray')
        self.axes.set_xticks([])
        self.axes.set_yticks([])
        self.draw()
    
    def clear(self):
        """清除图表"""
        self.fig.clear()
        self.axes = self.fig.add_subplot(111)
        self.draw()
    
    def reset_view(self):
        """重置视图到初始状态"""
        self.clear()
        self.axes.text(0.5, 0.5, '加载数据后选择字段绘图', 
                      ha='center', va='center', transform=self.axes.transAxes,
                      fontsize=12, color='gray')
        self.axes.set_xticks([])
        self.axes.set_yticks([])
        self.draw()
    
    def plot_line(self, x_data: np.ndarray, y_data_dict: Dict[str, np.ndarray],
                 title: str = "", x_label: str = "", y_label: str = ""):
        """绘制折线图"""
        self.clear()
        
        for label, y_data in y_data_dict.items():
            if y_data.ndim == 1:
                self.axes.plot(x_data, y_data, label=label, linewidth=2)
            elif y_data.ndim == 2:
                n_cols = y_data.shape[1]
                colors = cm.viridis(np.linspace(0, 1, n_cols))
                
                for i in range(n_cols):
                    self.axes.plot(x_data, y_data[:, i], 
                                color=colors[i], alpha=0.7, linewidth=1)
                
                sm = plt.cm.ScalarMappable(cmap='viridis', 
                                        norm=plt.Normalize(0, n_cols-1))
                sm.set_array([])
                cbar = self.fig.colorbar(sm, ax=self.axes, pad=0.02)
                cbar.set_label(f'{label} index', fontsize=10)
        
        self.axes.set_title(title, fontsize=14, fontweight='bold')
        self.axes.set_xlabel(x_label, fontsize=12)
        self.axes.set_ylabel(y_label, fontsize=12)
        self.axes.grid(True, alpha=0.3)
        
        self.fig.tight_layout()
        self.draw()
    
    def plot_stacked(self, x_data: np.ndarray, y_data: np.ndarray,
                 title: str = "", x_label: str = "", y_label: str = "",
                 cmap_name: str = "GnBu", reverse: bool = False):
        """纯色渐变堆积图"""
        self.clear()
        
        cmap = plt.get_cmap(cmap_name)
        
        if y_data.ndim == 1:
            color = cmap(0.7)
            self.axes.fill_between(x_data, 0, y_data, color=color)
            self.axes.plot(x_data, y_data, color=cmap(0.9), linewidth=1)
            
        elif y_data.ndim == 2:
            n_layers = y_data.shape[1]
            
            # 使用更饱和的颜色范围
            start = 0.4 if not reverse else 0.95
            end = 0.95 if not reverse else 0.4
            
            bottom = np.zeros_like(x_data)
            
            for i in range(n_layers):
                t = start + (end - start) * i / max(n_layers - 1, 1)
                color = cmap(t)
                
                self.axes.fill_between(
                    x_data, bottom, bottom + y_data[:, i],
                    color=color
                )
                bottom += y_data[:, i]
            
            # 使用 colorbar 代替 legend（和 line 一致）
            sm = plt.cm.ScalarMappable(cmap=cmap_name, 
                                    norm=plt.Normalize(0, n_layers - 1))
            sm.set_array([])
            cbar = self.fig.colorbar(sm, ax=self.axes, pad=0.02)
            cbar.set_label(f'{y_label} index', fontsize=10)
        
        self.axes.set_title(title, fontsize=14, fontweight='bold')
        self.axes.set_xlabel(x_label, fontsize=12)
        self.axes.set_ylabel(y_label, fontsize=12)
        self.axes.grid(True, alpha=0.3, linestyle='--')
        
        self.fig.tight_layout()
        self.draw()

    
    def plot_histogram(self, data: np.ndarray, title: str = "", 
                      x_label: str = "", y_label: str = "频率"):
        """绘制直方图"""
        self.clear()
        
        if data.ndim == 1:
            self.axes.hist(data, bins=50, alpha=0.7, edgecolor='black')
            self.axes.set_title(title, fontsize=14, fontweight='bold')
            self.axes.set_xlabel(x_label, fontsize=12)
            self.axes.set_ylabel(y_label, fontsize=12)
            self.axes.grid(True, alpha=0.3)
        elif data.ndim == 2:
            n_cols = min(3, data.shape[1])
            n_rows = (data.shape[1] + n_cols - 1) // n_cols
            
            self.fig.clear()
            
            for i in range(data.shape[1]):
                ax = self.fig.add_subplot(n_rows, n_cols, i + 1)
                ax.hist(data[:, i], bins=30, alpha=0.7, edgecolor='black')
                ax.set_title(f'维度 {i}')
                ax.grid(True, alpha=0.3)
            
            self.fig.suptitle(title, fontsize=14, fontweight='bold')
        
        self.fig.tight_layout()
        self.draw()
    
    def plot_scatter(self, x_data: np.ndarray, y_data: np.ndarray,
                    title: str = "", x_label: str = "", y_label: str = "",cmap=None,c=None):
        """绘制散点图"""
        self.clear()
        
        if y_data.ndim == 1:
            self.axes.scatter(x_data, y_data, c=c,cmap=cmap, alpha=0.6, s=20)
        elif y_data.ndim == 2:
            colors = cm.viridis(np.linspace(0, 1, y_data.shape[1]))
            
            for i in range(y_data.shape[1]):
                self.axes.scatter(x_data, y_data[:, i], alpha=0.6, s=20,
                                 color=colors[i], label=f'维度 {i}')
        
        self.axes.set_title(title, fontsize=14, fontweight='bold')
        self.axes.set_xlabel(x_label, fontsize=12)
        self.axes.set_ylabel(y_label, fontsize=12)
        self.axes.grid(True, alpha=0.3)
        
        if y_data.ndim == 2:
            self.axes.legend(loc='best', fontsize=10)
        
        self.fig.tight_layout()
        self.draw()
    
    def plot_heatmap(self, data: np.ndarray, title: str = ""):
        """绘制热力图"""
        self.clear()
        
        if data.ndim == 2:
            im = self.axes.imshow(data.T, aspect='auto', cmap='viridis',
                                 interpolation='nearest')
            self.fig.colorbar(im, ax=self.axes)
            
            self.axes.set_xlabel('时间步', fontsize=12)
            self.axes.set_ylabel('维度', fontsize=12)
        
        self.axes.set_title(title, fontsize=14, fontweight='bold')
        self.fig.tight_layout()
        self.draw()
    
    def plot_3d_surface(self, data: np.ndarray, title: str = "", 
                       x_label: str = "X", y_label: str = "Y", z_label: str = "值"):
        """绘制3D表面图"""
        self.clear()
        
        if data.ndim == 2:
            self.axes = self.fig.add_subplot(111, projection='3d')
            
            x = np.arange(data.shape[1])
            y = np.arange(data.shape[0])
            X, Y = np.meshgrid(x, y)
            
            surf = self.axes.plot_surface(X, Y, data, cmap='viridis',
                                         linewidth=0, antialiased=False,
                                         alpha=0.8)
            
            self.fig.colorbar(surf, ax=self.axes, shrink=0.5, aspect=5)
            
            self.axes.set_xlabel(x_label, fontsize=12)
            self.axes.set_ylabel(y_label, fontsize=12)
            self.axes.set_zlabel(z_label, fontsize=12)
            self.axes.set_title(title, fontsize=14, fontweight='bold')
            self.axes.view_init(elev=30, azim=45)
        
        self.fig.tight_layout()
        self.draw()
    
    def plot_3d_scatter(self, data: np.ndarray, title: str = "", 
                       x_label: str = "X", y_label: str = "Y", z_label: str = "值"):
        """绘制3D散点图"""
        self.clear()
        
        if data.ndim == 2:
            self.axes = self.fig.add_subplot(111, projection='3d')
            
            x = np.arange(data.shape[1])
            y = np.arange(data.shape[0])
            X, Y = np.meshgrid(x, y)
            
            X_flat = X.flatten()
            Y_flat = Y.flatten()
            Z_flat = data.flatten()
            
            scatter = self.axes.scatter(X_flat, Y_flat, Z_flat, 
                                       c=Z_flat, cmap='viridis',
                                       s=20, alpha=0.6)
            
            self.fig.colorbar(scatter, ax=self.axes, shrink=0.5, aspect=5)
            
            self.axes.set_xlabel(x_label, fontsize=12)
            self.axes.set_ylabel(y_label, fontsize=12)
            self.axes.set_zlabel(z_label, fontsize=12)
            self.axes.set_title(title, fontsize=14, fontweight='bold')
            self.axes.view_init(elev=30, azim=45)
        
        self.fig.tight_layout()
        self.draw()


# ==================== 数据分析界面 ====================
class DataAnalysisWidget(QWidget):
    """数据分析界面"""
    
    def __init__(self):
        super().__init__()
        self.data = None
        self.fields = []
        self.current_plot_type = "line"
        self.animation_timer = QTimer()
        self.animation_timer.timeout.connect(self.update_animation)
        self.is_animating = False
        self.current_step = 0
        self.max_step = 0
        
        self.setup_ui()
        
    def setup_ui(self):
        layout = QHBoxLayout()
        
        control_panel = self.create_control_panel()
        layout.addWidget(control_panel, 1)
        
        plot_area = self.create_plot_area()
        layout.addWidget(plot_area, 3)
        
        self.setLayout(layout)
    
    def create_control_panel(self) -> QWidget:
        """创建控制面板"""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        
        content_widget = QWidget()
        layout = QVBoxLayout(content_widget)
        
        # 文件加载
        file_group = QGroupBox("数据加载")
        file_layout = QVBoxLayout()
        
        self.btn_load = QPushButton("加载监控数据文件")
        self.btn_load.clicked.connect(self.load_data)
        file_layout.addWidget(self.btn_load)
        
        self.lbl_file = QLabel("未加载文件")
        self.lbl_file.setWordWrap(True)
        file_layout.addWidget(self.lbl_file)
        
        file_group.setLayout(file_layout)
        layout.addWidget(file_group)
        
        # 字段选择
        field_group = QGroupBox("数据字段")
        field_layout = QVBoxLayout()
        
        self.list_fields = QListWidget()
        self.list_fields.setSelectionMode(QListWidget.ExtendedSelection)
        self.list_fields.itemSelectionChanged.connect(self.on_field_selection_changed)
        self.list_fields.setMaximumHeight(200)
        field_layout.addWidget(self.list_fields)
        
        field_group.setLayout(field_layout)
        layout.addWidget(field_group)
        
        # 绘图设置
        plot_group = QGroupBox("绘图设置")
        plot_layout = QFormLayout()
        
        self.combo_plot_type = QComboBox()
        self.combo_plot_type.addItems([
            "折线图", "堆积图", "直方图", "散点图", "热力图", "3D表面图", "3D散点图"
        ])
        self.combo_plot_type.currentTextChanged.connect(self.on_plot_type_changed)
        plot_layout.addRow("图表类型:", self.combo_plot_type)
        
        self.combo_x_axis = QComboBox()
        plot_layout.addRow("X轴:", self.combo_x_axis)
        
        # 二维数组处理模式
        mode_group = QGroupBox("二维数组处理模式")
        mode_layout = QVBoxLayout()
        
        self.radio_slice = QRadioButton("切片模式（查看单个切片）")
        self.radio_stat = QRadioButton("统计模式（查看所有切片的统计）")
        self.radio_slice.setChecked(True)
        
        self.mode_button_group = QButtonGroup()
        self.mode_button_group.addButton(self.radio_slice, 0)
        self.mode_button_group.addButton(self.radio_stat, 1)
        self.mode_button_group.buttonClicked.connect(self.on_mode_changed)
        
        mode_layout.addWidget(self.radio_slice)
        mode_layout.addWidget(self.radio_stat)
        mode_group.setLayout(mode_layout)
        plot_layout.addRow(mode_group)
        
        # 热力图显示模式
        self.radio_single_step = QRadioButton("显示单个步数")
        self.radio_all_steps = QRadioButton("显示所有步数")
        self.radio_single_step.setChecked(True)
        
        heatmap_mode_group = QButtonGroup()
        heatmap_mode_group.addButton(self.radio_single_step, 0)
        heatmap_mode_group.addButton(self.radio_all_steps, 1)
        
        heatmap_mode_layout = QHBoxLayout()
        heatmap_mode_layout.addWidget(self.radio_single_step)
        heatmap_mode_layout.addWidget(self.radio_all_steps)
        plot_layout.addRow("热力图模式:", heatmap_mode_layout)
        
        # 视角选择
        self.combo_view_axis = QComboBox()
        self.combo_view_axis.addItems(["行视角 (axis=0)", "列视角 (axis=1)"])
        self.combo_view_axis.setEnabled(True)
        self.combo_view_axis.currentTextChanged.connect(self.on_view_axis_changed)
        plot_layout.addRow("视角:", self.combo_view_axis)
        
        # 切片索引选择
        self.spin_slice_index = QSpinBox()
        self.spin_slice_index.setMinimum(0)
        self.spin_slice_index.setMaximum(100)
        self.spin_slice_index.setValue(0)
        self.spin_slice_index.setEnabled(False)
        plot_layout.addRow("切片索引:", self.spin_slice_index)
        
        # 统计方法选择
        self.combo_stat_method = QComboBox()
        self.combo_stat_method.addItems([
            "sum", "mean", "std", "var", "min", "max", 
            "median", "percentile_25", "percentile_75", 
            "skew", "kurtosis", "range", "iqr"
        ])
        self.combo_stat_method.setCurrentText("mean")
        self.combo_stat_method.setEnabled(False)
        plot_layout.addRow("统计方法:", self.combo_stat_method)
        
        # 步数范围选择
        select_range_group = QGroupBox("步数范围选择")
        select_range_layout = QFormLayout()
        self.range_double_slider = DoubleSlider()
        self.range_double_slider.setRange(0, 100)
        self.range_double_slider.setEnabled(True)
        self.range_double_slider.setValues(0, 100)
        select_range_layout.addRow('选择统计步数范围:', self.range_double_slider)
        select_range_group.setLayout(select_range_layout)
        plot_layout.addRow(select_range_group)

        # 步数选择
        step_group = QGroupBox("步数选择")
        step_layout = QFormLayout()

        self.spin_step = QSpinBox()
        self.spin_step.setMinimum(0)
        self.spin_step.setMaximum(100)
        self.spin_step.setValue(0)
        self.spin_step.setEnabled(False)
        self.spin_step.valueChanged.connect(self.on_step_changed)
        step_layout.addRow("当前步数:", self.spin_step)

        self.slider_step = QSlider(Qt.Horizontal)
        self.slider_step.setMinimum(0)
        self.slider_step.setMaximum(100)
        self.slider_step.setValue(0)
        self.slider_step.setEnabled(False)
        self.slider_step.valueChanged.connect(self.on_slider_step_changed)
        step_layout.addRow("快速浏览:", self.slider_step)

        self.lbl_step_range = QLabel("显示第NaN步信息")
        step_layout.addRow("训练步数", self.lbl_step_range)

        step_group.setLayout(step_layout)
        plot_layout.addRow(step_group)
        
        # 动态变化控制
        dynamic_group = QGroupBox("动态变化控制")
        dynamic_layout = QFormLayout()
        
        self.spin_step_size = QSpinBox()
        self.spin_step_size.setMinimum(1)
        self.spin_step_size.setMaximum(100)
        self.spin_step_size.setValue(1)
        dynamic_layout.addRow("变化步长:", self.spin_step_size)
        
        self.spin_interval = QSpinBox()
        self.spin_interval.setMinimum(10)
        self.spin_interval.setMaximum(5000)
        self.spin_interval.setValue(500)
        self.spin_interval.setSuffix(" ms")
        dynamic_layout.addRow("变化间隔:", self.spin_interval)
        
        self.btn_start = QPushButton("开始变化")
        self.btn_stop = QPushButton("停止变化")
        self.btn_stop.setEnabled(False)
        
        self.btn_start.clicked.connect(self.start_animation)
        self.btn_stop.clicked.connect(self.stop_animation)
        
        button_layout = QHBoxLayout()
        button_layout.addWidget(self.btn_start)
        button_layout.addWidget(self.btn_stop)
        dynamic_layout.addRow("控制:", button_layout)
        
        dynamic_group.setLayout(dynamic_layout)
        plot_layout.addRow(dynamic_group)
        
        plot_group.setLayout(plot_layout)
        layout.addWidget(plot_group)
        
        # 绘图按钮
        self.btn_plot = QPushButton("绘制图表")
        self.btn_plot.clicked.connect(self.plot_chart)
        self.btn_plot.setEnabled(False)
        
        self.btn_reset = QPushButton("重置视图")
        self.btn_reset.clicked.connect(self.reset_view)
        self.btn_load_last = QPushButton("重新加载")
        self.btn_load_last.clicked.connect(self.reload_and_update)
        button_layout = QHBoxLayout()
        button_layout.addWidget(self.btn_plot)
        button_layout.addWidget(self.btn_reset)
        button_layout.addWidget(self.btn_load_last)
        
        auto_group = QGroupBox("自动化")
        auto_layout = QHBoxLayout()
        auto_group.setLayout(auto_layout)
        self.auto_load = QCheckBox("启用自动加载")
        self.auto_load.stateChanged.connect(self.toggle_auto_load)
        self.auto_updata = QCheckBox("启用自动更新")
        self.auto_timer = QTimer(self)
        self.auto_timer.timeout.connect(self.auto_action)
        auto_layout.addWidget(self.auto_load)
        auto_layout.addWidget(self.auto_updata)
        layout.addWidget(auto_group)

        layout.addLayout(button_layout)
        
        layout.addStretch()
        
        scroll.setWidget(content_widget)
        
        return scroll
    def toggle_auto_load(self, state):
        if state == 2:
            #print("timer is run")
            self.auto_timer.start(120000)
        else:
            self.auto_timer.stop()
    def reload_and_update(self):
        if self.flie_path is not None:
            self.load_data(self.flie_path)
        if self.last_select is not None:
            name = self.last_select
            for i in range(self.list_fields.count()):
                item = self.list_fields.item(i)
                data = item.data(Qt.UserRole)
                if data and data.name == name:
                    self.list_fields.setCurrentItem(item)
                    break
            self.plot_chart()
    def auto_action(self):
        #print('auto action')
        if self.flie_path is not None and self.auto_load.isChecked():
            self.load_data(self.flie_path)
        if self.auto_updata.isChecked():
            name = self.last_select
            for i in range(self.list_fields.count()):
                item = self.list_fields.item(i)
                data = item.data(Qt.UserRole)
                if data and data.name == name:
                    self.list_fields.setCurrentItem(item)
                    break
            self.plot_chart()

    def create_plot_area(self) -> QWidget:
        """创建绘图区域"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        self.canvas = PlotCanvas(self, width=10, height=8)
        
        self.toolbar = NavigationToolbar(self.canvas, self)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)
        
        return widget
    
    def load_data(self,file_path=None):
        """加载数据"""
        #print(file_path)
        if not file_path:
            file_path, _ = QFileDialog.getOpenFileName(
                self, "选择监控数据文件", "", "Zip文件(*.zip);;所有文件(*)"
            )
        self.flie_path = file_path
        if file_path:
            try:
                self.data = DataAnalyzer.load_from_zip(file_path)
                self.fields = DataAnalyzer.analyze_data_structure(self.data)
                
                self.update_field_list()
                self.update_x_axis_combo()
                self.lbl_file.setText(f"已加载: {file_path}")
                self.btn_plot.setEnabled(True)
                
                if len(self.data) > 1:
                    max_step = len(self.data) - 2
                    self.spin_step.setMaximum(max_step)
                    self.slider_step.setMaximum(max_step)
                    self.range_double_slider.setRange(0, max_val=max_step)
                    self.range_double_slider.setValues(0, large_val=max_step)
                    self.spin_step.setValue(0)
                    self.slider_step.setValue(0)
                    self.lbl_step_range.setText(f"显示第{max_step}步信息")
                
                #QMessageBox.information(self, "成功", f"成功加载数据，共 {len(self.data)-1} 个数据点")
                
            except Exception as e:
                pass
                #QMessageBox.critical(self, "错误", f"加载数据失败: {str(e)}")
    
    def update_field_list(self):
        """更新字段列表"""
        self.list_fields.clear()
        
        for field in self.fields:
            item_text = f"{field.name} ({field.data_type})"
            if field.shape:
                item_text += f" {field.shape}"
            if field.description:
                item_text += f" - {field.description}"
            
            item = QListWidgetItem(item_text)
            item.setData(Qt.UserRole, field)
            self.list_fields.addItem(item)
    
    def update_x_axis_combo(self):
        """更新X轴选择框"""
        self.combo_x_axis.clear()
        
        for field in self.fields:
            if field.data_type == 'scalar':
                self.combo_x_axis.addItem(field.name, field)
    
    def on_field_selection_changed(self):
        """字段选择改变时的处理"""
        selected_items = self.list_fields.selectedItems()
        
        if selected_items:
            field = selected_items[0].data(Qt.UserRole)
            self.last_select = field.name
            if field.data_type == '2d_array':
                self.combo_view_axis.setEnabled(True)
                self.radio_single_step.setEnabled(True)
                #self.radio_all_steps.setEnabled(True)
                
                if self.radio_slice.isChecked():
                    self.spin_slice_index.setEnabled(True)
                    #self.combo_stat_method.setEnabled(False)
                else:
                    #self.spin_slice_index.setEnabled(False)
                    self.combo_stat_method.setEnabled(True)
                
                if field.shape:
                    if self.combo_view_axis.currentText() == "行视角 (axis=0)":
                        self.spin_slice_index.setMaximum(field.shape[0] - 1)
                    else:
                        self.spin_slice_index.setMaximum(field.shape[1] - 1)
                    self.spin_slice_index.setValue(0)
            else:
                #self.combo_view_axis.setEnabled(False)
                #self.spin_slice_index.setEnabled(False)
                #self.combo_stat_method.setEnabled(False)
                pass
                #self.radio_single_step.setEnabled(False)
                #self.radio_all_steps.setEnabled(False)
    
    def on_view_axis_changed(self):
        """视角改变时的处理"""
        selected_items = self.list_fields.selectedItems()
        if selected_items:
            field = selected_items[0].data(Qt.UserRole)
            if field.data_type == '2d_array' and field.shape:
                if self.combo_view_axis.currentText() == "行视角 (axis=0)":
                    self.spin_slice_index.setMaximum(field.shape[0] - 1)
                else:
                    self.spin_slice_index.setMaximum(field.shape[1] - 1)
                self.spin_slice_index.setValue(0)
    
    def on_slider_step_changed(self, value):
        """Slider步数改变时的处理"""
        self.spin_step.setValue(value)
    
    def on_mode_changed(self):
        """处理模式改变"""
        if self.radio_slice.isChecked():
            self.spin_slice_index.setEnabled(True)
            self.combo_stat_method.setEnabled(False)
        else:
            self.spin_slice_index.setEnabled(False)
            self.combo_stat_method.setEnabled(True)
    
    def on_plot_type_changed(self, plot_type: str):
        """图表类型改变时的处理"""
        self.current_plot_type = plot_type
        
        if plot_type == "热力图":
            self.combo_x_axis.setEnabled(True)
            self.radio_single_step.setEnabled(True)
            self.radio_all_steps.setEnabled(True)
            
            selected_items = self.list_fields.selectedItems()
            if selected_items:
                field = selected_items[0].data(Qt.UserRole)
                if field.data_type == '2d_array':
                    self.spin_step.setEnabled(self.radio_single_step.isChecked())
                    self.slider_step.setEnabled(self.radio_single_step.isChecked())
                else:
                    self.spin_step.setEnabled(False)
                    self.slider_step.setEnabled(False)
                    #self.radio_single_step.setEnabled(False)
                    self.radio_all_steps.setEnabled(False)
            
        elif plot_type in ["3D表面图", "3D散点图"]:
            self.combo_x_axis.setEnabled(False)
            #self.combo_view_axis.setEnabled(False)
            self.spin_slice_index.setEnabled(False)
            self.combo_stat_method.setEnabled(False)
            self.spin_step.setEnabled(True)
            self.slider_step.setEnabled(True)
            #self.radio_single_step.setEnabled(False)
            self.radio_all_steps.setEnabled(False)
        else:
            self.combo_x_axis.setEnabled(True)
            self.spin_step.setEnabled(False)
            self.slider_step.setEnabled(False)
            self.radio_single_step.setEnabled(False)
            self.radio_all_steps.setEnabled(False)
            
            selected_items = self.list_fields.selectedItems()
            if selected_items:
                field = selected_items[0].data(Qt.UserRole)
                if field.data_type == '2d_array':
                    #self.combo_view_axis.setEnabled(True)
                    if self.radio_slice.isChecked():
                        self.spin_slice_index.setEnabled(True)
                        self.combo_stat_method.setEnabled(False)
                    else:
                        self.spin_slice_index.setEnabled(False)
                        self.combo_stat_method.setEnabled(True)
                else:
                    #self.combo_view_axis.setEnabled(False)
                    self.spin_slice_index.setEnabled(False)
                    self.combo_stat_method.setEnabled(False)
    
    def on_step_changed(self, value):
        """步数改变时的处理"""
        pass
    
    def start_animation(self):
        """开始动态变化"""
        if not self.data:
            QMessageBox.warning(self, "警告", "请先加载数据")
            return
        
        selected_items = self.list_fields.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "警告", "请选择要动态变化的字段")
            return
        
        field = selected_items[0].data(Qt.UserRole)
        
        plot_type = self.combo_plot_type.currentText()
        if plot_type not in ["热力图", "3D表面图", "3D散点图"]:
            QMessageBox.warning(self, "警告", "当前图表类型不支持动态变化")
            return
        
        self.current_step = self.spin_step.value()
        self.max_step = len(self.data) - 2
        
        interval = self.spin_interval.value()
        self.animation_timer.start(interval)
        
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.is_animating = True
    
    def stop_animation(self):
        """停止动态变化"""
        self.animation_timer.stop()
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.is_animating = False
    
    def update_animation(self):
        """更新动画帧"""
        if not self.is_animating:
            return
        
        step_size = self.spin_step_size.value()
        self.current_step += step_size
        
        if self.current_step > self.max_step:
            self.current_step = 0
        
        self.spin_step.setValue(self.current_step)
        self.slider_step.setValue(self.current_step)
        
        self.plot_chart()
    
    def plot_chart(self):
        """绘制图表"""
        if not self.data or not self.fields:
            QMessageBox.warning(self, "警告", "请先加载数据")
            return
        
        selected_items = self.list_fields.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "警告", "请选择要绘制的字段")
            return
        
        try:
            plot_type = self.combo_plot_type.currentText()
            
            if plot_type == "折线图":
                self.plot_line_chart(selected_items)
            elif plot_type == "堆积图":
                self.plot_stacked_chart(selected_items)
            elif plot_type == "直方图":
                self.plot_histogram_chart(selected_items)
            elif plot_type == "散点图":
                self.plot_scatter_chart(selected_items)
            elif plot_type == "热力图":
                self.plot_heatmap_chart(selected_items)
            elif plot_type == "3D表面图":
                self.plot_3d_surface_chart(selected_items)
            elif plot_type == "3D散点图":
                self.plot_3d_scatter_chart(selected_items)
                
        except Exception as e:
            QMessageBox.critical(self, "错误", f"绘图失败: {str(e)}")
    
    @staticmethod
    def truncate_by_step(cute_min, cute_max, x_data: np.ndarray, y_data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """截断x_data和y_data的值"""
        if len(y_data.shape) == 3:
            y_data = y_data[cute_min:cute_max, :, :]
        elif len(y_data.shape) == 2:
            y_data = y_data[cute_min:cute_max, :]
        else:
            y_data = y_data[cute_min:cute_max]

        return x_data[cute_min:cute_max], y_data
    
    def plot_line_chart(self, selected_items):
        """绘制折线图"""
        x_field = self.combo_x_axis.currentData()
        if not x_field:
            QMessageBox.warning(self, "警告", "请选择X轴字段")
            return
        
        x_data = DataAnalyzer.extract_data(self.data, x_field.name)
        cute_min, cute_max = self.range_double_slider.getValues()
        
        y_data_dict = {}
        for item in selected_items:
            field = item.data(Qt.UserRole)
            
            if field.data_type == 'scalar':
                y_data = DataAnalyzer.extract_data(self.data, field.name)
                x_data, y_data = self.truncate_by_step(cute_min, cute_max, x_data, y_data)
                y_data_dict[field.name] = y_data
            elif field.data_type in ['1d_array', '2d_array']:
                if field.data_type == '1d_array':
                    y_data = DataAnalyzer.extract_data(self.data, field.name)
                    x_data, y_data = self.truncate_by_step(cute_min, cute_max, x_data, y_data)
                    y_data_dict[field.name] = y_data
                else:
                    if self.radio_slice.isChecked():
                        slice_index = self.spin_slice_index.value()
                        
                        view_axis = 0
                        if self.combo_view_axis.isEnabled():
                            if self.combo_view_axis.currentText() == "行视角 (axis=0)":
                                view_axis = 0
                            elif self.combo_view_axis.currentText() == "列视角 (axis=1)":
                                view_axis = 1
                        
                        y_data = DataAnalyzer.extract_data(
                            self.data, field.name, 
                            mode="slice",
                            slice_index=slice_index,
                            view_axis=view_axis
                        )
                        x_data, y_data = self.truncate_by_step(cute_min, cute_max, x_data, y_data)
                    else:
                        stat_method = self.combo_stat_method.currentText()
                        
                        view_axis = 0
                        if self.combo_view_axis.isEnabled():
                            if self.combo_view_axis.currentText() == "行视角 (axis=0)":
                                view_axis = 0
                            elif self.combo_view_axis.currentText() == "列视角 (axis=1)":
                                view_axis = 1
                        
                        y_data = DataAnalyzer.extract_data(
                            self.data, field.name,
                            mode="stat",
                            view_axis=view_axis,
                            stat_method=stat_method
                        )
                        x_data, y_data = self.truncate_by_step(cute_min, cute_max, x_data, y_data)
                    y_data_dict[field.name] = y_data
        
        self.canvas.plot_line(x_data, y_data_dict,
                             title=f"{x_field.name} vs {[key for key in y_data_dict.keys()]}",
                             x_label=x_field.name,
                             y_label="值")
    
    def plot_stacked_chart(self, selected_items):
        """绘制堆积图"""
        if len(selected_items) != 1:
            QMessageBox.warning(self, "警告", "堆积图只能选择一个字段")
            return
        
        field = selected_items[0].data(Qt.UserRole)
        
        x_field = self.combo_x_axis.currentData()
        if not x_field:
            QMessageBox.warning(self, "警告", "请选择X轴字段")
            return
        
        x_data = DataAnalyzer.extract_data(self.data, x_field.name)
        
        if field.data_type == 'scalar':
            y_data = DataAnalyzer.extract_data(self.data, field.name)
            cute_min, cute_max = self.range_double_slider.getValues()
            x_data, y_data = self.truncate_by_step(cute_min, cute_max, x_data, y_data)
        elif field.data_type in ['1d_array', '2d_array']:
            if field.data_type == '1d_array':
                y_data = DataAnalyzer.extract_data(self.data, field.name)
                cute_min, cute_max = self.range_double_slider.getValues()
                x_data, y_data = self.truncate_by_step(cute_min, cute_max, x_data, y_data)
            else:
                if self.radio_slice.isChecked():
                    slice_index = self.spin_slice_index.value()
                    
                    view_axis = 0
                    if self.combo_view_axis.isEnabled():
                        if self.combo_view_axis.currentText() == "行视角 (axis=0)":
                            view_axis = 0
                        elif self.combo_view_axis.currentText() == "列视角 (axis=1)":
                            view_axis = 1
                    
                    y_data = DataAnalyzer.extract_data(
                        self.data, field.name, 
                        mode="slice",
                        slice_index=slice_index,
                        view_axis=view_axis
                    )
                    cute_min, cute_max = self.range_double_slider.getValues()
                    x_data, y_data = self.truncate_by_step(cute_min, cute_max, x_data, y_data)
                else:
                    stat_method = self.combo_stat_method.currentText()
                    
                    view_axis = 0
                    if self.combo_view_axis.isEnabled():
                        if self.combo_view_axis.currentText() == "行视角 (axis=0)":
                            view_axis = 0
                        elif self.combo_view_axis.currentText() == "列视角 (axis=1)":
                            view_axis = 1
                    
                    y_data = DataAnalyzer.extract_data(
                        self.data, field.name,
                        mode="stat",
                        view_axis=view_axis,
                        stat_method=stat_method
                    )
                    cute_min, cute_max = self.range_double_slider.getValues()
                    x_data, y_data = self.truncate_by_step(cute_min, cute_max, x_data, y_data)
        else:
            QMessageBox.warning(self, "警告", "不支持的字段类型")
            return
        
        self.canvas.plot_stacked(x_data, y_data,
                                title=f"{x_field.name} vs {field.name} (堆积图)",
                                x_label=x_field.name,
                                y_label=field.name)
    
    def plot_histogram_chart(self, selected_items):
        """绘制直方图"""
        if len(selected_items) != 1:
            QMessageBox.warning(self, "警告", "直方图只能选择一个字段")
            return
        cute_min, cute_max = self.range_double_slider.getValues()
        field = selected_items[0].data(Qt.UserRole)
        
        if field.data_type == 'scalar':
            data = DataAnalyzer.extract_data(self.data, field.name)
            data = data[cute_min:cute_max]
        elif field.data_type in ['1d_array', '2d_array']:
            if field.data_type == '1d_array':
                data = DataAnalyzer.extract_data(self.data, field.name)
                data = data[cute_min:cute_max]
            else:
                if self.radio_slice.isChecked():
                    slice_index = self.spin_slice_index.value()
                    
                    view_axis = 0
                    if self.combo_view_axis.isEnabled():
                        if self.combo_view_axis.currentText() == "行视角 (axis=0)":
                            view_axis = 0
                        elif self.combo_view_axis.currentText() == "列视角 (axis=1)":
                            view_axis = 1
                    
                    data = DataAnalyzer.extract_data(
                        self.data, field.name, 
                        mode="slice",
                        slice_index=slice_index,
                        view_axis=view_axis
                    )
                    data = data[cute_min:cute_max]
                else:
                    stat_method = self.combo_stat_method.currentText()
                    
                    view_axis = 0
                    if self.combo_view_axis.isEnabled():
                        if self.combo_view_axis.currentText() == "行视角 (axis=0)":
                            view_axis = 0
                        elif self.combo_view_axis.currentText() == "列视角 (axis=1)":
                            view_axis = 1
                    
                    data = DataAnalyzer.extract_data(
                        self.data, field.name,
                        mode="stat",
                        view_axis=view_axis,
                        stat_method=stat_method
                    )
                    data = data[cute_min:cute_max]
        else:
            QMessageBox.warning(self, "警告", "不支持的字段类型")
            return
        
        self.canvas.plot_histogram(data,
                                  title=f"{field.name} 分布直方图",
                                  x_label=field.name)
    
    def plot_scatter_chart(self, selected_items):
        """绘制散点图"""
        x_field = self.combo_x_axis.currentData()
        if not x_field:
            QMessageBox.warning(self, "警告", "请选择X轴字段")
            return
        
        x_data = DataAnalyzer.extract_data(self.data, x_field.name)
        cute_min, cute_max = self.range_double_slider.getValues()
        
        field = selected_items[0].data(Qt.UserRole)
        
        if field.data_type == 'scalar':
            y_data = DataAnalyzer.extract_data(self.data, field.name)
            x_data, y_data = self.truncate_by_step(cute_min, cute_max, x_data, y_data)
        elif field.data_type in ['1d_array', '2d_array']:
            if field.data_type == '1d_array':
                y_data = DataAnalyzer.extract_data(self.data, field.name)
                x_data, y_data = self.truncate_by_step(cute_min, cute_max, x_data, y_data)
            else:
                if self.radio_slice.isChecked():
                    slice_index = self.spin_slice_index.value()
                    
                    view_axis = 0
                    if self.combo_view_axis.isEnabled():
                        if self.combo_view_axis.currentText() == "行视角 (axis=0)":
                            view_axis = 0
                        elif self.combo_view_axis.currentText() == "列视角 (axis=1)":
                            view_axis = 1
                    
                    y_data = DataAnalyzer.extract_data(
                        self.data, field.name, 
                        mode="slice",
                        slice_index=slice_index,
                        view_axis=view_axis
                    )
                    x_data, y_data = self.truncate_by_step(cute_min, cute_max, x_data, y_data)
                else:
                    stat_method = self.combo_stat_method.currentText()
                    
                    view_axis = 0
                    if self.combo_view_axis.isEnabled():
                        if self.combo_view_axis.currentText() == "行视角 (axis=0)":
                            view_axis = 0
                        elif self.combo_view_axis.currentText() == "列视角 (axis=1)":
                            view_axis = 1
                    
                    y_data = DataAnalyzer.extract_data(
                        self.data, field.name,
                        mode="stat",
                        view_axis=view_axis,
                        stat_method=stat_method
                    )
                    x_data, y_data = self.truncate_by_step(cute_min, cute_max, x_data, y_data)
        else:
            QMessageBox.warning(self, "警告", "不支持的字段类型")
            return
        
        self.canvas.plot_scatter(x_data, y_data,
            c=np.arange(len(x_data)),  # 索引作为颜色
            cmap='viridis',            # 或 'plasma', 'coolwarm'
            title=f"{x_field.name} vs {field.name} (散点图)",
            x_label=x_field.name,
            y_label=field.name)
    
    def plot_heatmap_chart(self, selected_items):
        """绘制热力图"""
        if len(selected_items) != 1:
            QMessageBox.warning(self, "警告", "热力图只能选择一个字段")
            return
        
        field = selected_items[0].data(Qt.UserRole)
        
        if field.data_type == 'scalar':
            QMessageBox.warning(self, "警告", "热力图需要数组数据")
            self.stop_animation()
            return
        
        if field.data_type == '1d_array':
            x_field = self.combo_x_axis.currentData()
            if not x_field:
                QMessageBox.warning(self, "警告", "请选择X轴字段")
                return
            
            x_data = DataAnalyzer.extract_data(self.data, x_field.name)
            y_data = DataAnalyzer.extract_data(self.data, field.name)
            
            self.canvas.plot_heatmap(y_data,
                                    title=f"{field.name} 热力图 (X轴: {x_field.name})")
            
        elif field.data_type == '2d_array':
            if self.radio_single_step.isChecked():
                step_index = self.spin_step.value()
                data = DataAnalyzer.get_2d_array_at_step(self.data, field.name, step_index, 
                                                         self.spin_step_size.value(), 
                                                         self.combo_stat_method.currentText())

                if data is None:
                    QMessageBox.warning(self, "警告", f"第{step_index}步的数据不可用")
                    return
                
                self.canvas.plot_heatmap(data,
                                        title=f"{field.name} - 第{step_index}步")
            else:
                data = DataAnalyzer.extract_data(self.data, field.name)
                
                self.canvas.plot_heatmap(data,
                                        title=f"{field.name} 热力图 (随时间变化)")
    
    def plot_3d_surface_chart(self, selected_items):
        """绘制3D表面图"""
        if len(selected_items) != 1:
            QMessageBox.warning(self, "警告", "3D图只能选择一个字段")
            return
        
        field = selected_items[0].data(Qt.UserRole)
        
        if field.data_type != '2d_array':
            QMessageBox.warning(self, "警告", "3D图需要二维数组数据")
            return
        
        step_index = self.spin_step.value()
        data = DataAnalyzer.get_2d_array_at_step(self.data, field.name, step_index)
        
        if data is None:
            QMessageBox.warning(self, "警告", f"第{step_index}步的数据不可用")
            return
        
        self.canvas.plot_3d_surface(data,
                                title=f"{field.name} - 第{step_index}步 (3D表面图)",
                                x_label="列索引",
                                y_label="行索引",
                                z_label="值")
    
    def plot_3d_scatter_chart(self, selected_items):
        """绘制3D散点图"""
        if len(selected_items) != 1:
            QMessageBox.warning(self, "警告", "3D图只能选择一个字段")
            return
        
        field = selected_items[0].data(Qt.UserRole)
        
        if field.data_type != '2d_array':
            QMessageBox.warning(self, "警告", "3D图需要二维数组数据")
            return
        
        step_index = self.spin_step.value()
        data = DataAnalyzer.get_2d_array_at_step(self.data, field.name, step_index)
        
        if data is None:
            QMessageBox.warning(self, "警告", f"第{step_index}步的数据不可用")
            return
        
        self.canvas.plot_3d_scatter(data,
                                title=f"{field.name} - 第{step_index}步 (3D散点图)",
                                x_label="列索引",
                                y_label="行索引",
                                z_label="值")
    
    def reset_view(self):
        """重置视图"""
        self.canvas.reset_view()


# ==================== 主窗口 ====================
class DataAnalyzerMainWindow(QMainWindow):
    """数据分析器主窗口"""
    
    def __init__(self):
        super().__init__()
        self.setup_ui()
        
    def setup_ui(self):
        """设置界面"""
        self.setWindowTitle("数据分析器 v1.0")
        self.setGeometry(100, 100, 1400, 900)
        
        # 创建中心部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 主布局
        main_layout = QVBoxLayout(central_widget)
        
        # 创建数据分析界面
        self.analysis_widget = DataAnalysisWidget()
        main_layout.addWidget(self.analysis_widget)
        
        # 状态栏
        self.status_bar = self.statusBar()
        self.status_bar.showMessage("就绪 - 请加载数据文件")
        
        # 菜单栏
        self.setup_menu_bar()
        
    def setup_menu_bar(self):
        """设置菜单栏"""
        menubar = self.menuBar()
        
        # 文件菜单
        file_menu = menubar.addMenu("文件")
        
        load_data_action = file_menu.addAction("加载数据")
        load_data_action.triggered.connect(self.analysis_widget.load_data)
        
        file_menu.addSeparator()
        
        exit_action = file_menu.addAction("退出")
        exit_action.triggered.connect(self.close)
        
        # 帮助菜单
        help_menu = menubar.addMenu("帮助")
        
        about_action = help_menu.addAction("关于")
        about_action.triggered.connect(self.show_about)
        
    def show_about(self):
        """显示关于对话框"""
        about_text = """
        数据分析器 v1.0
        
        功能:
        - 加载监控数据文件
        - 分析数据结构
        - 多种图表类型可视化
        - 支持标量、一维数组、二维数组数据
        - 动态变化控制
        - 步数范围选择
        
        支持的图表类型:
        - 折线图
        - 堆积图
        - 直方图
        - 散点图
        - 热力图
        - 3D表面图
        - 3D散点图
        
        基于PySide6和Matplotlib开发
        --By 薛智宸
        """
        
        QMessageBox.about(self, "关于数据分析器", about_text)


# ==================== Matplotlib中文支持设置 ====================
def setup_matplotlib():
    """设置Matplotlib支持中文显示"""
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    import os
    
    plt.rcParams['axes.unicode_minus'] = False
    
    # 检测是否为 WSL
    is_wsl = False
    try:
        with open('/proc/version', 'r') as f:
            is_wsl = 'microsoft' in f.read().lower()
    except:
        pass
    
    available_fonts = [f.name for f in fm.fontManager.ttflist]
    
    if is_wsl:
        windows_font_paths = [
            '/mnt/c/Windows/Fonts/msyh.ttc',
            '/mnt/c/Windows/Fonts/msyhbd.ttc',
            '/mnt/c/Windows/Fonts/simhei.ttf',
            '/mnt/c/Windows/Fonts/simsun.ttc',
            '/mnt/c/Windows/Fonts/simfang.ttf',
            '/mnt/c/Windows/Fonts/simkai.ttf',
        ]
        
        for font_path in windows_font_paths:
            if os.path.exists(font_path):
                try:
                    font_added = False
                    for font in fm.fontManager.ttflist:
                        if font.fname == font_path:
                            font_added = True
                            break
                    
                    if not font_added:
                        fm.fontManager.addfont(font_path)
                        available_fonts = [f.name for f in fm.fontManager.ttflist]
                        print(f"已添加字体文件: {font_path}")
                except Exception as e:
                    print(f"添加字体失败 {font_path}: {e}")
    
    font_priority = [
        'Microsoft YaHei',
        'SimHei',
        'SimSun',
        'FangSong',
        'KaiTi',
        'WenQuanYi Micro Hei',
        'Noto Sans CJK SC',
        'DejaVu Sans',
    ]
    
    selected_font = None
    for font_name in font_priority:
        if font_name in available_fonts:
            selected_font = font_name
            break
    
    if selected_font:
        plt.rcParams['font.sans-serif'] = [selected_font]
        print(f"使用字体: {selected_font}")
    else:
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
        print("未找到中文字体，使用默认字体: DejaVu Sans")


# ==================== 主函数 ====================
def main():
    """主函数"""
    # 设置Matplotlib
    setup_matplotlib()
    
    # 检查是否已经存在 QApplication 实例
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    
    # 设置应用程序样式
    app.setStyle('Fusion')
    
    # 设置应用程序信息
    app.setApplicationName("数据分析器")
    app.setOrganizationName("Data Analysis Tool")
    
    # 创建并显示主窗口
    window = DataAnalyzerMainWindow()
    window.show()
    
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
