"""
实验管理模块
- 参数记录
- 实验结果对比
- 实验可复现性
"""
import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from config.settings import (
    RESULT_DIR,
    FactorTimingConfig,
    SectorGATConfig,
    RegimeConfig,
    EnsembleConfig,
    BacktestConfig,
)

logger = logging.getLogger(__name__)


class ExperimentTracker:
    """实验跟踪器"""

    def __init__(self, experiment_name: str):
        self.name = experiment_name
        self.exp_dir = RESULT_DIR / experiment_name
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        self.start_time = time.time()
        self.log = {
            "name": experiment_name,
            "start_time": datetime.now().isoformat(),
            "configs": {},
            "metrics": {},
            "notes": [],
        }

    def log_config(self, name: str, config):
        """记录配置"""
        if hasattr(config, "__dataclass_fields__"):
            self.log["configs"][name] = asdict(config)
        elif isinstance(config, dict):
            self.log["configs"][name] = config
        else:
            self.log["configs"][name] = str(config)

    def log_metrics(self, phase: str, metrics: Dict[str, float]):
        """记录指标"""
        # 转换numpy类型
        clean = {}
        for k, v in metrics.items():
            if isinstance(v, (np.floating, np.integer)):
                clean[k] = float(v)
            elif isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
                clean[k] = None
            else:
                clean[k] = v
        self.log["metrics"][phase] = clean
        logger.info(f"[{phase}] {clean}")

    def log_note(self, note: str):
        """记录备注"""
        self.log["notes"].append({
            "time": datetime.now().isoformat(),
            "note": note,
        })

    def save(self):
        """保存实验记录"""
        self.log["end_time"] = datetime.now().isoformat()
        self.log["duration_seconds"] = time.time() - self.start_time

        path = self.exp_dir / "experiment_log.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.log, f, indent=2, ensure_ascii=False, default=str)
        logger.info(f"实验记录已保存: {path}")

    def save_artifact(self, name: str, data: Any):
        """保存实验产物"""
        import pickle
        path = self.exp_dir / f"{name}.pkl"
        with open(path, "wb") as f:
            pickle.dump(data, f)
        logger.info(f"产物已保存: {path}")


class ExperimentComparer:
    """实验对比器"""

    @staticmethod
    def compare(experiment_names: list) -> Dict:
        """对比多个实验的指标"""
        results = {}
        for name in experiment_names:
            log_path = RESULT_DIR / name / "experiment_log.json"
            if log_path.exists():
                with open(log_path, "r") as f:
                    results[name] = json.load(f)
            else:
                logger.warning(f"实验 {name} 的记录不存在")

        if not results:
            return {}

        # 构建对比表
        comparison = {}
        for exp_name, log in results.items():
            metrics = {}
            for phase, phase_metrics in log.get("metrics", {}).items():
                for k, v in phase_metrics.items():
                    metrics[f"{phase}/{k}"] = v
            comparison[exp_name] = metrics

        return comparison

    @staticmethod
    def print_comparison(comparison: Dict):
        """打印对比表"""
        if not comparison:
            print("无实验可对比")
            return

        all_keys = set()
        for metrics in comparison.values():
            all_keys.update(metrics.keys())
        all_keys = sorted(all_keys)

        # 表头
        exp_names = list(comparison.keys())
        header = f"{'Metric':40s}" + "".join(f"{n:>20s}" for n in exp_names)
        print("\n" + "=" * len(header))
        print(header)
        print("=" * len(header))

        for key in all_keys:
            row = f"{key:40s}"
            for name in exp_names:
                val = comparison[name].get(key, "N/A")
                if isinstance(val, float):
                    row += f"{val:>20.4f}"
                else:
                    row += f"{str(val):>20s}"
            print(row)

        print("=" * len(header) + "\n")
