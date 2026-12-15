"""
training_progress.py
====================
基于 rich 的训练进度监控，替换 core_utils.py 中散乱的 print 语句。

特点：
  - 进度条实时更新，不刷屏
  - 训练/验证各一行简洁 epoch summary
  - 关键指标颜色标注（AUC 绿/黄/红）
  - 跨 epoch 自动追踪最优值并标注 ▲
  - 混淆矩阵只在每折最后一个 epoch 或 verbose=True 时打印
"""
from __future__ import annotations
import time
from contextlib import contextmanager
from typing import Optional

import numpy as np

from rich.console import Console
from rich.progress import (
    Progress, BarColumn, TextColumn,
    TimeRemainingColumn, MofNCompleteColumn, TaskID,
)
from rich.table import Table
from rich import box

# 全局 Console（force_terminal=True 保证非 TTY 环境也有颜色）
_con = Console(highlight=False, force_terminal=True)


# ─────────────────────────────────────────────
# 辅助：带颜色的数字字符串
# ─────────────────────────────────────────────
def _c(val: float, thresholds: tuple, colors: tuple, fmt: str = ".4f") -> str:
    """根据阈值给数字着色，thresholds 从高到低。"""
    for t, c in zip(thresholds, colors):
        if val >= t:
            return f"[{c}]{val:{fmt}}[/{c}]"
    return f"[dim]{val:{fmt}}[/dim]"


def _auc_str(v: float) -> str:
    return _c(v, (0.87, 0.82, 0.75), ("bold green", "green", "yellow"))


def _f1_str(v: float) -> str:
    return _c(v, (0.55, 0.45, 0.35), ("bold green", "green", "yellow"))


def _loss_str(v: float) -> str:
    return _c(v, (0, 0), ("cyan", "cyan"), fmt=".4f")   # loss 统一青色


def _acc_str(v: float) -> str:
    return f"[white]{v:.1%}[/white]"


def _delta(cur: float, best: float, higher_better: bool = True) -> str:
    improved = (cur > best) if higher_better else (cur < best)
    return " [bold green]▲[/bold green]" if improved else ""


# ─────────────────────────────────────────────
# 主监控类
# ─────────────────────────────────────────────
class ProgressMonitor:
    """
    用法（替换 train_loop_MultiRes / validate_MultiRes 内的 print 逻辑）：

        monitor = ProgressMonitor(fold=cur, max_epochs=args.max_epochs,
                                  n_classes=args.n_classes)

        with monitor.train_epoch(epoch, n_batches) as upd:
            for batch_idx, batch in enumerate(loader):
                ...
                upd(loss=running_loss, acc=running_acc)
        monitor.end_train_epoch(epoch, train_loss, train_acc, class_accs)

        with monitor.val_epoch(epoch, n_batches) as upd:
            for batch_idx, batch in enumerate(loader):
                ...
                upd(loss=running_val_loss)
        monitor.end_val_epoch(epoch, val_loss, val_acc, auc, f1_macro,
                              f1_weighted, bacc, cm)
    """

    def __init__(self, fold: int, max_epochs: int, n_classes: int,
                 verbose_cm: bool = False):
        self.fold = fold
        self.max_epochs = max_epochs
        self.n_classes = n_classes
        self.verbose_cm = verbose_cm

        # 最优值追踪
        self._best_auc = -1.0
        self._best_f1 = -1.0
        self._best_bacc = -1.0
        self._best_loss = float("inf")

        # 用于 print_best_summary
        self._history: list[dict] = []

    # ── fold 标题 ──────────────────────────────
    def print_fold_header(self, n_train: int, n_val: int):
        _con.rule(
            f"[bold cyan]Fold {self.fold}[/bold cyan]  "
            f"train {n_train}  val {n_val}",
            style="cyan",
        )

    # ── 进度条 context managers ────────────────
    @contextmanager
    def train_epoch(self, epoch: int, n_batches: int):
        """with monitor.train_epoch(epoch, n) as upd: upd(loss=x, acc=y)"""
        desc = (f"[cyan]F{self.fold}[/cyan] "
                f"[white]E{epoch:02d}/{self.max_epochs - 1:02d}[/white] "
                f"[dim]train[/dim]")
        with Progress(
            TextColumn("{task.description}", justify="left"),
            BarColumn(bar_width=28, complete_style="cyan", finished_style="cyan"),
            MofNCompleteColumn(),
            TextColumn("  loss [yellow]{task.fields[loss]}[/yellow]"),
            TextColumn("acc [green]{task.fields[acc]}[/green]"),
            TimeRemainingColumn(compact=True),
            console=_con,
            transient=True,       # 完成后清除进度条
            refresh_per_second=12,
        ) as prog:
            task: TaskID = prog.add_task(
                desc, total=n_batches, loss="-.----", acc="--.-%")

            def updater(loss: float, acc: float):
                prog.update(task, advance=1,
                            loss=f"{loss:.4f}", acc=f"{acc:.1%}")

            yield updater

    @contextmanager
    def val_epoch(self, epoch: int, n_batches: int):
        """with monitor.val_epoch(epoch, n) as upd: upd(loss=x)"""
        desc = (f"[cyan]F{self.fold}[/cyan] "
                f"[white]E{epoch:02d}/{self.max_epochs - 1:02d}[/white] "
                f"[dim]val  [/dim]")
        with Progress(
            TextColumn("{task.description}", justify="left"),
            BarColumn(bar_width=28, complete_style="blue", finished_style="blue"),
            MofNCompleteColumn(),
            TextColumn("  loss [yellow]{task.fields[loss]}[/yellow]"),
            TimeRemainingColumn(compact=True),
            console=_con,
            transient=True,
            refresh_per_second=12,
        ) as prog:
            task: TaskID = prog.add_task(
                desc, total=n_batches, loss="-.----")

            def updater(loss: float):
                prog.update(task, advance=1, loss=f"{loss:.4f}")

            yield updater

    # ── epoch 结束后的摘要行 ───────────────────
    def end_train_epoch(self, epoch: int, train_loss: float, train_acc: float,
                        class_accs: list[tuple]):
        """
        class_accs: [(acc, correct, count), ...] — acc_logger.get_summary 的输出
        """
        parts = [f"  c{i} {a:.1%}" for i, (a, _, _) in enumerate(class_accs) if a is not None]
        cls_str = "  ".join(parts)

        prefix = f"[cyan]F{self.fold}[/cyan] [white]E{epoch:02d}[/white] [dim]train[/dim]"
        _s = " [dim]┆[/dim] "
        _con.print(
            f"{prefix}  "
            f"loss {_loss_str(train_loss)}{_s}"
            f"acc {_acc_str(train_acc)}{_s}"
            f"[dim]{cls_str}[/dim]"
        )

    def end_val_epoch(self, epoch: int, val_loss: float, val_acc: float,
                      auc: float, f1_macro: float, f1_weighted: float,
                      bacc: float, cm: Optional[np.ndarray] = None,
                      is_last: bool = False):
        """
        is_last=True 时强制打印混淆矩阵。
        """
        _con.rule(style="dim")
        auc_delta = _delta(auc, self._best_auc)
        f1_delta = _delta(f1_macro, self._best_f1)
        bacc_delta = _delta(bacc, self._best_bacc)

        self._best_auc = max(self._best_auc, auc)
        self._best_f1 = max(self._best_f1, f1_macro)
        self._best_bacc = max(self._best_bacc, bacc)
        self._best_loss = min(self._best_loss, val_loss)

        self._history.append(dict(
            epoch=epoch, auc=auc, f1_macro=f1_macro,
            f1_weighted=f1_weighted, bacc=bacc,
            val_loss=val_loss, val_acc=val_acc,
        ))

        prefix = f"[cyan]F{self.fold}[/cyan] [white]E{epoch:02d}[/white] [dim]val  [/dim]"
        _s = " [dim]┆[/dim] "
        _con.print(
            f"{prefix}  "
            f"AUC {_auc_str(auc)}{auc_delta}{_s}"
            f"F1 {_f1_str(f1_macro)}{f1_delta}{_s}"
            f"BA {_c(bacc, (0.55, 0.48, 0), ('green', 'yellow', 'dim'), '.4f')}{bacc_delta}{_s}"
            f"acc {_acc_str(val_acc)}{_s}"
            f"loss {_loss_str(val_loss)}"
        )

        if cm is not None and (self.verbose_cm or is_last):
            self._print_cm(cm, epoch)

    # ── 混淆矩阵 ──────────────────────────────
    def _print_cm(self, cm: np.ndarray, epoch: int):
        n = cm.shape[0]
        names = (["LUAD", "LUSC"] if n == 2
                 else [f"c{i}" for i in range(n)])

        t = Table(box=box.SIMPLE, show_header=True,
                  title=f"[dim]Confusion Matrix  F{self.fold} E{epoch:02d}[/dim]",
                  title_style="dim", padding=(0, 1))
        t.add_column("true \\ pred", style="dim", no_wrap=True)
        for name in names:
            t.add_column(name, justify="right", style="white")

        total_per_row = cm.sum(axis=1)
        for i, name in enumerate(names):
            cells = []
            for j in range(n):
                v = int(cm[i, j])
                if i == j:
                    cells.append(f"[bold green]{v}[/bold green]")
                elif v > 0:
                    cells.append(f"[red]{v}[/red]")
                else:
                    cells.append("[dim]0[/dim]")
            recall = cm[i, i] / max(1, total_per_row[i])
            t.add_row(f"{name} ({int(total_per_row[i])})", *cells,
                      end_section=(i == n - 1))

        _con.print(t)

    # ── 全折最终 val/test 结果 ────────────────
    def print_final_summary(self, val_auc: float, val_f1: float, val_acc: float,
                            test_auc: float, test_f1: float, test_acc: float,
                            val_f1_w: float = None, test_f1_w: float = None):
        _con.rule(f"[bold cyan]Fold {self.fold}  Final[/bold cyan]", style="cyan")
        _val_f1w = f"  F1w {_f1_str(val_f1_w)}" if val_f1_w is not None else ""
        _test_f1w = f"  F1w {_f1_str(test_f1_w)}" if test_f1_w is not None else ""
        _con.print(
            f"  val   AUC {_auc_str(val_auc)}  "
            f"F1m {_f1_str(val_f1)}  "
            f"{_val_f1w}  "
            f"acc {_acc_str(val_acc)}\n"
            f"  test  AUC {_auc_str(test_auc)}  "
            f"F1m {_f1_str(test_f1)}  "
            f"{_test_f1w}  "
            f"acc {_acc_str(test_acc)}"
        )
        _con.rule(style="dim")

    # ── 全折最优汇总 ──────────────────────────
    def print_best_summary(self):
        if not self._history:
            return
        best_auc = max(self._history, key=lambda x: x["auc"])
        best_f1 = max(self._history, key=lambda x: x["f1_macro"])
        best_bacc = max(self._history, key=lambda x: x["bacc"])

        _con.rule(f"[bold cyan]Fold {self.fold}  Best[/bold cyan]", style="cyan")
        _con.print(
            f"  AUC    {_auc_str(best_auc['auc'])}  @ E{best_auc['epoch']:02d}\n"
            f"  F1     {_f1_str(best_f1['f1_macro'])}  @ E{best_f1['epoch']:02d}\n"
            f"  BalAcc {_c(best_bacc['bacc'], (0.55, 0.48, 0), ('green', 'yellow', 'dim'), '.4f')}"
            f"  @ E{best_bacc['epoch']:02d}"
        )
        _con.rule(style="dim")


# ─────────────────────────────────────────────
# 便捷函数：checkpoint 加载提示
# ─────────────────────────────────────────────
def print_checkpoint_loaded(fold: int, epoch: int, auc: float,
                            f1: float, metric: str = "auc"):
    _con.print(
        f"[dim]↑ loaded best checkpoint[/dim]  "
        f"[cyan]F{fold}[/cyan] E{epoch:02d}  "
        f"AUC {_auc_str(auc)}  F1 {_f1_str(f1)}  "
        f"[dim](metric={metric})[/dim]"
    )


def print_early_stop(fold: int, epoch: int):
    _con.print(
        f"[yellow]⚑ early stop[/yellow]  "
        f"[cyan]F{fold}[/cyan] @ E{epoch:02d}"
    )
