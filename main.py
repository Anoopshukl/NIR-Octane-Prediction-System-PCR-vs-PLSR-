import sys
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('QtAgg')
import matplotlib.pyplot as plt
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, QPushButton, QFileDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox, QSpinBox, QTextEdit, QMessageBox, QTableWidget, QTableWidgetItem, QHeaderView, QSplitter, QProgressBar)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_predict, KFold
from sklearn.metrics import mean_squared_error, r2_score



# Utility Functions
def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def sep(y_true, y_pred):
    residuals = y_true - y_pred
    if len(residuals) <= 1:
        return 0.0
    return np.sqrt(np.sum((residuals - np.mean(residuals)) ** 2) / (len(residuals) - 1))


def bias(y_true, y_pred):
    return np.mean(y_pred - y_true)


# Matplotlib Canvas
class MplCanvas(FigureCanvas):
    def __init__(self, parent=None):
        self.fig, self.axs = plt.subplots(2, 3, figsize=(15, 8))
        super().__init__(self.fig)
        self.setParent(parent)
        self.fig.tight_layout(rect=[0, 0, 1, 0.96])


# Main Window
class OctanePLSRApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("----------")
        self.resize(1500, 900)

        self.df = None
        self.X = None
        self.y = None
        self.wavelengths = None
        self.model_package = None
        self.results_table_data = []
        self.init_ui()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        title = QLabel("Octane Prediction 'PCR vs PLSR'")
        title.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_layout.addWidget(title)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        # ---------------- Left Panel ----------------
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        splitter.addWidget(left_widget)
        file_group = QGroupBox("Dataset / Model Controls")
        file_layout = QGridLayout(file_group)
        self.file_label = QLabel("No file loaded")
        self.file_label.setWordWrap(True)

        self.btn_load_csv = QPushButton("Load Octane CSV")
        self.btn_load_csv.clicked.connect(self.load_csv)

        self.btn_train = QPushButton("Train Real Model")
        self.btn_train.clicked.connect(self.train_model)
        self.btn_train.setEnabled(False)

        self.btn_save_model = QPushButton("Save PLSR Model")
        self.btn_save_model.clicked.connect(self.save_model)
        self.btn_save_model.setEnabled(False)

        self.btn_predict_unknown = QPushButton("Predict Unknown Samples")
        self.btn_predict_unknown.clicked.connect(self.predict_unknown_samples)
        self.btn_predict_unknown.setEnabled(False)

        self.btn_save_fig = QPushButton("Save Dashboard PNG")
        self.btn_save_fig.clicked.connect(self.save_figure)
        self.btn_save_fig.setEnabled(False)

        self.comp_spin = QSpinBox()
        self.comp_spin.setRange(2, 50)
        self.comp_spin.setValue(15)

        self.cv_spin = QSpinBox()
        self.cv_spin.setRange(2, 20)
        self.cv_spin.setValue(10)

        file_layout.addWidget(QLabel("CSV File:"), 0, 0)
        file_layout.addWidget(self.file_label, 0, 1, 1, 2)
        file_layout.addWidget(self.btn_load_csv, 1, 0, 1, 3)
        file_layout.addWidget(QLabel("Max Components:"), 2, 0)
        file_layout.addWidget(self.comp_spin, 2, 1, 1, 2)
        file_layout.addWidget(QLabel("CV Folds:"), 3, 0)
        file_layout.addWidget(self.cv_spin, 3, 1, 1, 2)
        file_layout.addWidget(self.btn_train, 4, 0, 1, 3)
        file_layout.addWidget(self.btn_save_model, 5, 0, 1, 3)
        file_layout.addWidget(self.btn_predict_unknown, 6, 0, 1, 3)
        file_layout.addWidget(self.btn_save_fig, 7, 0, 1, 3)
        left_layout.addWidget(file_group)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        left_layout.addWidget(self.progress)

        summary_group = QGroupBox("Model Summary")
        summary_layout = QVBoxLayout(summary_group)
        self.summary_text = QTextEdit()
        self.summary_text.setReadOnly(True)
        summary_layout.addWidget(self.summary_text)
        left_layout.addWidget(summary_group)

        results_group = QGroupBox("Prediction Results")
        results_layout = QVBoxLayout(results_group)
        self.results_table = QTableWidget()
        self.results_table.setColumnCount(3)
        self.results_table.setHorizontalHeaderLabels(["Sample", "Actual", "Predicted"])
        self.results_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        results_layout.addWidget(self.results_table)
        left_layout.addWidget(results_group)

        # ----------- Right Panel ----------
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        splitter.addWidget(right_widget)

        self.canvas = MplCanvas(self)
        self.toolbar = NavigationToolbar(self.canvas, self)
        right_layout.addWidget(self.toolbar)
        right_layout.addWidget(self.canvas)

        splitter.setSizes([420, 1080])

    
    # Load CSV
    def load_csv(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Open CSV File", "", "CSV Files (*.csv)")
        if not file_path:
            return
        try:
            self.df = pd.read_csv(file_path)
            if self.df.shape[1] < 3:
                raise ValueError("CSV must have at least one target column and spectral columns.")

            self.y = self.df.iloc[:, 0].values
            self.X = self.df.iloc[:, 1:].values
            self.wavelengths = self.df.columns[1:]

            self.file_label.setText(os.path.basename(file_path))
            self.summary_text.setText(
                f"Loaded successfully\n\n"
                f"Rows (samples): {self.X.shape[0]}\n"
                f"Columns (wavelengths): {self.X.shape[1]}\n"
                f"Target: {self.df.columns[0]}"
            )
            self.btn_train.setEnabled(True)
            QMessageBox.information(self, "Loaded", "Dataset loaded successfully.")
        except Exception as e:
            QMessageBox.critical(self, "Load Error", str(e))

    
    # Build Models
    def build_pcr_model(self, n_components):
        return Pipeline([
            ('scaler', StandardScaler()),
            ('pca', PCA(n_components=n_components)),
            ('regressor', LinearRegression())])

    def build_plsr_model(self, n_components):
        return Pipeline([('scaler', StandardScaler()), ('pls', PLSRegression(n_components=n_components))])

    
    # Train Model
    def train_model(self):
        if self.X is None or self.y is None:
            QMessageBox.warning(self, "No Data", "Please load a CSV file first.")
            return
        try:
            self.progress.setValue(5)
            max_components = self.comp_spin.value()
            cv_folds = self.cv_spin.value()

            X_train, X_test, y_train, y_test = train_test_split(self.X, self.y, test_size=0.2, random_state=42)

            cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
            pcr_rmsecv = []
            plsr_rmsecv = []

            for n in range(1, max_components + 1):
                pcr_model = self.build_pcr_model(n)
                y_cv_pcr = cross_val_predict(pcr_model, X_train, y_train, cv=cv)
                pcr_rmsecv.append(rmse(y_train, y_cv_pcr))

                plsr_model = self.build_plsr_model(n)
                y_cv_pls = cross_val_predict(plsr_model, X_train, y_train, cv=cv).ravel()
                plsr_rmsecv.append(rmse(y_train, y_cv_pls))

                self.progress.setValue(int(10 + (n / max_components) * 40))

            best_pcr = np.argmin(pcr_rmsecv) + 1
            best_plsr = np.argmin(plsr_rmsecv) + 1

            pcr_model = self.build_pcr_model(best_pcr)
            plsr_model = self.build_plsr_model(best_plsr)

            pcr_model.fit(X_train, y_train)
            plsr_model.fit(X_train, y_train)

            y_train_pred_pcr = pcr_model.predict(X_train)
            y_train_pred_pls = plsr_model.predict(X_train).ravel()
            y_test_pred_pcr = pcr_model.predict(X_test)
            y_test_pred_pls = plsr_model.predict(X_test).ravel()
            y_cv_pcr = cross_val_predict(pcr_model, X_train, y_train, cv=cv)
            y_cv_pls = cross_val_predict(plsr_model, X_train, y_train, cv=cv).ravel()

            pcr_metrics = {
                "R2C": r2_score(y_train, y_train_pred_pcr),
                "RMSEC": rmse(y_train, y_train_pred_pcr),
                "R2CV": r2_score(y_train, y_cv_pcr),
                "RMSECV": rmse(y_train, y_cv_pcr),
                "R2P": r2_score(y_test, y_test_pred_pcr),
                "RMSEP": rmse(y_test, y_test_pred_pcr),
                "SEP": sep(y_test, y_test_pred_pcr),
                "Bias": bias(y_test, y_test_pred_pcr)
            }

            plsr_metrics = {
                "R2C": r2_score(y_train, y_train_pred_pls),
                "RMSEC": rmse(y_train, y_train_pred_pls),
                "R2CV": r2_score(y_train, y_cv_pls),
                "RMSECV": rmse(y_train, y_cv_pls),
                "R2P": r2_score(y_test, y_test_pred_pls),
                "RMSEP": rmse(y_test, y_test_pred_pls),
                "SEP": sep(y_test, y_test_pred_pls),
                "Bias": bias(y_test, y_test_pred_pls)
            }

            self.model_package = {
                "model": plsr_model,
                "wavelengths": list(self.wavelengths),
                "target_name": self.df.columns[0],
                "best_components": best_plsr, "metrics": plsr_metrics}

            self.results_table_data = list(zip(range(1, len(y_test) + 1), y_test, y_test_pred_pls))
            self.update_results_table()
            self.update_summary(best_pcr, best_plsr, pcr_metrics, plsr_metrics)
            self.plot_dashboard(max_components, pcr_rmsecv, plsr_rmsecv, best_pcr, best_plsr, y_test, y_test_pred_pcr, y_test_pred_pls, X_train[0], pcr_metrics, plsr_metrics)

            self.progress.setValue(100)
            self.btn_save_model.setEnabled(True)
            self.btn_predict_unknown.setEnabled(True)
            self.btn_save_fig.setEnabled(True)
            QMessageBox.information(self, "Done", "Real octane model trained successfully.")

        except Exception as e:
            QMessageBox.critical(self, "Training Error", str(e))
            self.progress.setValue(0)

    
    # Update Summary
    def update_summary(self, best_pcr, best_plsr, pcr_metrics, plsr_metrics):
        text = f"""


DATASET SUMMARY
--------------------------
Samples        : {self.X.shape[0]}
Wavelengths    : {self.X.shape[1]}
Target         : {self.df.columns[0]}

BEST COMPONENTS
--------------------------
PCR            : {best_pcr}
PLSR           : {best_plsr}

PLSR METRICS
--------------------------
R² Calibration : {plsr_metrics['R2C']:.4f}
RMSEC          : {plsr_metrics['RMSEC']:.4f}
R² CV          : {plsr_metrics['R2CV']:.4f}
RMSECV         : {plsr_metrics['RMSECV']:.4f}
R² Prediction  : {plsr_metrics['R2P']:.4f}
RMSEP          : {plsr_metrics['RMSEP']:.4f}
SEP            : {plsr_metrics['SEP']:.4f}
Bias           : {plsr_metrics['Bias']:.4f}

PCR METRICS
--------------------------
R² Prediction  : {pcr_metrics['R2P']:.4f}
RMSEP          : {pcr_metrics['RMSEP']:.4f}
"""
        self.summary_text.setText(text)

    
    # Results Table
    def update_results_table(self):
        self.results_table.setRowCount(len(self.results_table_data))
        for row, (sample, actual, pred) in enumerate(self.results_table_data):
            self.results_table.setItem(row, 0, QTableWidgetItem(str(sample)))
            self.results_table.setItem(row, 1, QTableWidgetItem(f"{actual:.4f}"))
            self.results_table.setItem(row, 2, QTableWidgetItem(f"{pred:.4f}"))

    
    # Plot Dashboard
    def plot_dashboard(self, max_components, pcr_rmsecv, plsr_rmsecv, best_pcr, best_plsr,
                       y_test, y_test_pred_pcr, y_test_pred_pls, example_spectrum,
                       pcr_metrics, plsr_metrics):
        self.canvas.fig.clear()
        axs = self.canvas.fig.subplots(2, 3)
        self.canvas.fig.suptitle("Real Octane Prediction Model Dashboard", fontsize=14, fontweight='bold')

        axs[0, 0].plot(range(1, max_components + 1), pcr_rmsecv, marker='o', label='PCR RMSECV')
        axs[0, 0].plot(range(1, max_components + 1), plsr_rmsecv, marker='s', label='PLSR RMSECV')
        axs[0, 0].axvline(best_pcr, linestyle='--', alpha=0.7)
        axs[0, 0].axvline(best_plsr, linestyle='--', alpha=0.7)
        axs[0, 0].set_title("RMSECV vs Components")
        axs[0, 0].set_xlabel("Components")
        axs[0, 0].set_ylabel("RMSECV")
        axs[0, 0].grid(True)
        axs[0, 0].legend()

        axs[0, 1].scatter(y_test, y_test_pred_pls)
        axs[0, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
        axs[0, 1].set_title(f"PLSR Predicted vs Actual\nR²P={plsr_metrics['R2P']:.3f}")
        axs[0, 1].set_xlabel("Actual Octane")
        axs[0, 1].set_ylabel("Predicted Octane")
        axs[0, 1].grid(True)

        axs[0, 2].scatter(y_test, y_test_pred_pcr)
        axs[0, 2].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
        axs[0, 2].set_title(f"PCR Predicted vs Actual\nR²P={pcr_metrics['R2P']:.3f}")
        axs[0, 2].set_xlabel("Actual Octane")
        axs[0, 2].set_ylabel("Predicted Octane")
        axs[0, 2].grid(True)

        residuals = y_test - y_test_pred_pls
        axs[1, 0].scatter(y_test_pred_pls, residuals)
        axs[1, 0].axhline(0, linestyle='--')
        axs[1, 0].set_title("PLSR Residual Plot")
        axs[1, 0].set_xlabel("Predicted Octane")
        axs[1, 0].set_ylabel("Residual")
        axs[1, 0].grid(True)

        x_axis = np.arange(len(self.wavelengths))
        axs[1, 1].plot(x_axis, example_spectrum)
        tick_step = max(1, len(self.wavelengths) // 8)
        axs[1, 1].set_xticks(x_axis[::tick_step])
        axs[1, 1].set_xticklabels(self.wavelengths[::tick_step], rotation=45)
        axs[1, 1].set_title("Example NIR Spectrum")
        axs[1, 1].set_xlabel("Wavelength")
        axs[1, 1].set_ylabel("Intensity")
        axs[1, 1].grid(True)
        axs[1, 2].axis('off')
        summary_text = f"""
PLSR MODEL
-----------
Best Components : {best_plsr}
R² Calibration  : {plsr_metrics['R2C']:.4f}
RMSEC           : {plsr_metrics['RMSEC']:.4f}
R² CV           : {plsr_metrics['R2CV']:.4f}
RMSECV          : {plsr_metrics['RMSECV']:.4f}
R² Prediction   : {plsr_metrics['R2P']:.4f}
RMSEP           : {plsr_metrics['RMSEP']:.4f}
SEP             : {plsr_metrics['SEP']:.4f}
Bias            : {plsr_metrics['Bias']:.4f}
"""
        axs[1, 2].text(0.02, 0.98, summary_text, va='top', ha='left', fontsize=10, family='monospace')
        axs[1, 2].set_title("Model Summary")

        self.canvas.fig.tight_layout(rect=[0, 0, 1, 0.96])
        self.canvas.draw()

    
    # Save Model
    def save_model(self):
        if not self.model_package:
            QMessageBox.warning(self, "No Model", "Train the model first.")
            return
        file_path, _ = QFileDialog.getSaveFileName(self, "Save Model", "real_octane_plsr_model.pkl", "PKL Files (*.pkl)")
        if not file_path:
            return
        try:
            joblib.dump(self.model_package, file_path)
            QMessageBox.information(self, "Saved", f"Model saved successfully:\n{file_path}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", str(e))



    
    # Predict Unknown Samples
    def predict_unknown_samples(self):
        if not self.model_package:
            QMessageBox.warning(self, "No Model", "Train or load a model first.")
            return
        file_path, _ = QFileDialog.getOpenFileName(self, "Open Unknown Sample CSV", "", "CSV Files (*.csv)")
        if not file_path:
            return
        try:
            unknown_df = pd.read_csv(file_path)
            X_unknown = unknown_df.values
            predictions = self.model_package["model"].predict(X_unknown).ravel()
            save_path, _ = QFileDialog.getSaveFileName(self, "Save Prediction Results", "predicted_octane_results.csv", "CSV Files (*.csv)")
            if save_path:
                results = pd.DataFrame({"Predicted_Octane": predictions})
                results.to_csv(save_path, index=False)
                QMessageBox.information(self, "Prediction Done", f"Predictions saved:\n{save_path}")
        except Exception as e:
            QMessageBox.critical(self, "Prediction Error", str(e))


    
    # Save Figure
    def save_figure(self):
        file_path, _ = QFileDialog.getSaveFileName(self, "Save Dashboard Figure", "octane_dashboard.png", "PNG Files (*.png)")
        if not file_path:
            return
        try:
            self.canvas.fig.savefig(file_path, dpi=300, bbox_inches='tight')
            QMessageBox.information(self, "Saved", f"Dashboard saved:\n{file_path}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", str(e))

# Run App
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = OctanePLSRApp()
    window.show()
    sys.exit(app.exec())





