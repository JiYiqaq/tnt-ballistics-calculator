# -*- coding: utf-8 -*-
"""Management dialogs for Full-Lifecycle Automation:
1. `AccountVaultDialog`: DPAPI-encrypted multi-server account & daily quota manager.
2. `ServerRegistryDialog`: Built-in & future private-server rules + custom equipment template registration.
3. `BatchQueueDialog`: Multi-account sequential rotation & multi-instance concurrent queue builder.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..account_vault import AccountVault
from ..emulator_manager import EmulatorInstance
from ..profiles import get_app_dir, get_user_data_dir
from ..server_registry import (
    EquipmentRule,
    ServerLoginLayout,
    ServerManifest,
    ServerNavLayout,
    ServerRegistry,
)
from ..task_orchestrator import AutomationJob


class AccountVaultDialog(QDialog):
    """Manage `私服 -> 账号密码列表` (Windows DPAPI encrypted) and inspect/reset daily match quotas."""

    def __init__(
        self,
        registry: ServerRegistry,
        vault: AccountVault,
        *,
        initial_server_id: str = "",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("多服账号密码库（Windows DPAPI 本机加密）")
        self.resize(680, 500)
        self._registry = registry
        self._vault = vault
        self._initial_server_id = initial_server_id

        self._build_ui()
        self._reload_table()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        tip = QLabel("提示：密码采用 Windows 原生 DPAPI 绑定当前电脑用户加密存储，磁盘文件中绝不保存明文密码。")
        tip.setStyleSheet("color: #047857; font-size: 11px; font-weight: 600;")
        tip.setWordWrap(True)
        lay.addWidget(tip)

        # Table of saved accounts
        self.tbl = QTableWidget(0, 6)
        self.tbl.setHorizontalHeaderLabels(["启用", "所属私服", "游戏账号", "备注", "密码状态", "今日已刷"])
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.verticalHeader().setDefaultSectionSize(30)
        self.tbl.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tbl.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.tbl.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl.setColumnWidth(0, 46)
        self.tbl.itemSelectionChanged.connect(self._on_row_selected)
        lay.addWidget(self.tbl, 1)

        # Editor card
        form_card = QFrame()
        form_card.setObjectName("Card")
        grid = QGridLayout(form_card)
        grid.setContentsMargins(10, 8, 10, 8)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)

        self.cb_server = QComboBox()
        for srv in self._registry.list_servers():
            self.cb_server.addItem(f"{srv.name} ({srv.drop_summary or f'每日{srv.daily_match_quota}局'})", srv.server_id)
        if self._initial_server_id:
            idx = self.cb_server.findData(self._initial_server_id)
            if idx >= 0:
                self.cb_server.setCurrentIndex(idx)

        self.ed_username = QLineEdit()
        self.ed_username.setPlaceholderText("输入游戏登录账号（如 100001）")

        self.ed_password = QLineEdit()
        self.ed_password.setEchoMode(QLineEdit.EchoMode.Password)
        self.ed_password.setPlaceholderText("输入登录密码（编辑已有号时留空则保持原密码）")

        self.ed_remark = QLineEdit()
        self.ed_remark.setPlaceholderText("可选备注（如：Q7大号 / 小号1）")

        self.sp_custom_quota = QSpinBox()
        self.sp_custom_quota.setRange(0, 999)
        self.sp_custom_quota.setSpecialValueText("跟随私服默认")
        self.sp_custom_quota.setSuffix(" 局/日")

        self.chk_enabled = QCheckBox("参与批量轮刷")
        self.chk_enabled.setChecked(True)

        grid.addWidget(QLabel("私服"), 0, 0)
        grid.addWidget(self.cb_server, 0, 1, 1, 3)

        grid.addWidget(QLabel("账号"), 1, 0)
        grid.addWidget(self.ed_username, 1, 1)
        grid.addWidget(QLabel("密码"), 1, 2)
        grid.addWidget(self.ed_password, 1, 3)

        grid.addWidget(QLabel("备注"), 2, 0)
        grid.addWidget(self.ed_remark, 2, 1)
        grid.addWidget(QLabel("配额"), 2, 2)
        grid.addWidget(self.sp_custom_quota, 2, 3)

        act_row = QHBoxLayout()
        act_row.addWidget(self.chk_enabled)
        act_row.addStretch()

        btn_save = QPushButton("＋ 保存 / 更新账号")
        btn_save.setObjectName("PrimaryBtn")
        btn_save.clicked.connect(self._on_save_account)

        btn_reset = QPushButton("清零今日已刷")
        btn_reset.setObjectName("MiniBtn")
        btn_reset.clicked.connect(self._on_reset_today)

        btn_del = QPushButton("删除账号")
        btn_del.setObjectName("MiniBtn")
        btn_del.clicked.connect(self._on_delete_account)

        btn_close = QPushButton("完成")
        btn_close.setObjectName("MiniBtn")
        btn_close.clicked.connect(self.accept)

        act_row.addWidget(btn_save)
        act_row.addWidget(btn_reset)
        act_row.addWidget(btn_del)
        act_row.addWidget(btn_close)
        grid.addLayout(act_row, 3, 0, 1, 4)
        lay.addWidget(form_card)

    def _reload_table(self) -> None:
        self.tbl.setRowCount(0)
        for acc in self._vault.list_accounts():
            srv = self._registry.get_server(acc.server_id)
            srv_name = srv.name if srv else acc.server_id
            default_q = srv.daily_match_quota if srv else 15
            quota = self._vault.target_quota_for(acc.server_id, acc.username, default_quota=default_q)
            done = self._vault.completed_today(acc.server_id, acc.username)
            s_done = self._vault.signin_stage_today(acc.server_id, acc.username)

            r = self.tbl.rowCount()
            self.tbl.insertRow(r)
            it_en = QTableWidgetItem("✓" if acc.enabled else "○")
            it_en.setData(Qt.ItemDataRole.UserRole, acc.account_id)
            it_en.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.tbl.setItem(r, 0, it_en)
            self.tbl.setItem(r, 1, QTableWidgetItem(srv_name))
            self.tbl.setItem(r, 2, QTableWidgetItem(acc.username))
            self.tbl.setItem(r, 3, QTableWidgetItem(acc.remark))
            self.tbl.setItem(r, 4, QTableWidgetItem("🔒已存密文" if acc.enc_password else "⚠未设密码"))
            self.tbl.setItem(r, 5, QTableWidgetItem(f"{done}/{quota}局 · 签{s_done}/2"))

    def _selected_account_id(self) -> str:
        row = self.tbl.currentRow()
        if row < 0:
            return ""
        it = self.tbl.item(row, 0)
        return str(it.data(Qt.ItemDataRole.UserRole) or "") if it else ""

    def _on_row_selected(self) -> None:
        aid = self._selected_account_id()
        acc = self._vault.get_account(aid)
        if acc is None:
            return
        idx = self.cb_server.findData(acc.server_id)
        if idx >= 0:
            self.cb_server.setCurrentIndex(idx)
        self.ed_username.setText(acc.username)
        self.ed_password.clear()
        self.ed_remark.setText(acc.remark)
        self.sp_custom_quota.setValue(acc.daily_target_override)
        self.chk_enabled.setChecked(acc.enabled)

    def _on_save_account(self) -> None:
        sid = str(self.cb_server.currentData() or "").strip()
        uname = self.ed_username.text().strip()
        pwd = self.ed_password.text()
        if not sid or not uname:
            QMessageBox.warning(self, "提示", "请先选择私服并填写游戏账号。")
            return
        existing = self._vault.find_account(sid, uname)
        if existing is None and not pwd:
            QMessageBox.warning(self, "提示", "新增账号请填写登录密码。")
            return
        self._vault.add_or_update_account(
            server_id=sid,
            username=uname,
            password=pwd if pwd else None,
            remark=self.ed_remark.text().strip(),
            enabled=self.chk_enabled.isChecked(),
            daily_target_override=int(self.sp_custom_quota.value()),
        )
        self._vault.save()
        self.ed_password.clear()
        self._reload_table()

    def _on_reset_today(self) -> None:
        aid = self._selected_account_id()
        acc = self._vault.get_account(aid)
        if acc is None:
            return
        self._vault.reset_today(acc.server_id, acc.username)
        self._vault.save()
        self._reload_table()

    def _on_delete_account(self) -> None:
        aid = self._selected_account_id()
        if not aid:
            return
        self._vault.delete_account(aid)
        self._vault.save()
        self._reload_table()


class ServerRegistryDialog(QDialog):
    """View/customize built-in servers (`Q7` / `这不是TNT`) and register future private servers + templates."""

    def __init__(
        self,
        registry: ServerRegistry,
        *,
        unregistered_packages: Optional[List[str]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("私服规则与新服扩展管理")
        self.resize(660, 520)
        self._registry = registry
        self._unregistered = list(unregistered_packages or [])
        self._custom_rules: List[EquipmentRule] = []

        self._build_ui()
        self._reload_server_combo()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        top = QHBoxLayout()
        top.addWidget(QLabel("选择私服"))
        self.cb_servers = QComboBox()
        self.cb_servers.currentIndexChanged.connect(self._on_server_picked)
        btn_new = QPushButton("＋ 新增其他私服")
        btn_new.setObjectName("MiniBtn")
        btn_new.clicked.connect(self._on_new_server)
        top.addWidget(self.cb_servers, 1)
        top.addWidget(btn_new)
        lay.addLayout(top)

        if self._unregistered:
            unreg_bar = QHBoxLayout()
            unreg_bar.addWidget(QLabel("扫描发现新客户端:"))
            self.cb_unreg = QComboBox()
            for pkg in self._unregistered:
                self.cb_unreg.addItem(pkg, pkg)
            btn_fill_pkg = QPushButton("一键填入新服包名")
            btn_fill_pkg.setObjectName("MiniBtn")
            btn_fill_pkg.clicked.connect(self._on_use_scanned_pkg)
            unreg_bar.addWidget(self.cb_unreg, 1)
            unreg_bar.addWidget(btn_fill_pkg)
            lay.addLayout(unreg_bar)

        card = QFrame()
        card.setObjectName("Card")
        grid = QGridLayout(card)
        grid.setContentsMargins(10, 8, 10, 8)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)

        self.ed_id = QLineEdit()
        self.ed_id.setPlaceholderText("唯一标识（如 qseven / tnt_s3）")
        self.ed_name = QLineEdit()
        self.ed_name.setPlaceholderText("显示名称（如 TNT 怀旧三服）")
        self.ed_pkg = QLineEdit()
        self.ed_pkg.setPlaceholderText("Android 包名（如 com.xxx.tnt）")
        self.ed_comp = QLineEdit()
        self.ed_comp.setPlaceholderText("启动 Activity（留空则在扫描时自动解析）")

        self.sp_quota = QSpinBox()
        self.sp_quota.setRange(0, 999)
        self.sp_quota.setSuffix(" 局/日")
        self.ed_drops = QLineEdit()
        self.ed_drops.setPlaceholderText("如：每日 15 镜片 + 15 蔚蓝之星")

        grid.addWidget(QLabel("标识ID"), 0, 0)
        grid.addWidget(self.ed_id, 0, 1)
        grid.addWidget(QLabel("服名称"), 0, 2)
        grid.addWidget(self.ed_name, 0, 3)

        grid.addWidget(QLabel("APK包名"), 1, 0)
        grid.addWidget(self.ed_pkg, 1, 1, 1, 3)

        grid.addWidget(QLabel("启动入口"), 2, 0)
        grid.addWidget(self.ed_comp, 2, 1, 1, 3)

        grid.addWidget(QLabel("每日局数"), 3, 0)
        grid.addWidget(self.sp_quota, 3, 1)
        grid.addWidget(QLabel("产出说明"), 3, 2)
        grid.addWidget(self.ed_drops, 3, 3)
        lay.addWidget(card)

        # Required Pre-Battle Loadout Rules Card
        eq_card = QFrame()
        eq_card.setObjectName("Card")
        eq_lay = QVBoxLayout(eq_card)
        eq_lay.setContentsMargins(10, 8, 10, 8)
        eq_lay.setSpacing(6)
        lbl_eq = QLabel("战前背包必检与自动穿戴项（按服独立生效）：")
        lbl_eq.setStyleSheet("color: #0f172a; font-size: 11.5px; font-weight: 700;")
        eq_lay.addWidget(lbl_eq)

        chk_grid = QGridLayout()
        self.chk_chalice = QCheckBox("禁忌血杯（扣自己血宝物）")
        self.chk_handheld = QCheckBox("手持类武器（神枪手技能前置）")
        self.chk_monocle = QCheckBox("探索镜片（结算给物品）")
        self.chk_azure = QCheckBox("蔚蓝之星（Q7等服专属掉落装）")
        chk_grid.addWidget(self.chk_chalice, 0, 0)
        chk_grid.addWidget(self.chk_handheld, 0, 1)
        chk_grid.addWidget(self.chk_monocle, 1, 0)
        chk_grid.addWidget(self.chk_azure, 1, 1)
        eq_lay.addLayout(chk_grid)

        custom_row = QHBoxLayout()
        self.lbl_custom_eq = QLabel("附加新服专属装备模板：无")
        self.lbl_custom_eq.setStyleSheet("color: #64748b; font-size: 11px;")
        btn_add_tpl = QPushButton("＋ 导入新服专属装备图标 (PNG)")
        btn_add_tpl.setObjectName("MiniBtn")
        btn_add_tpl.clicked.connect(self._on_import_custom_equip_png)
        custom_row.addWidget(self.lbl_custom_eq, 1)
        custom_row.addWidget(btn_add_tpl)
        eq_lay.addLayout(custom_row)
        lay.addWidget(eq_card)

        bot = QHBoxLayout()
        self.btn_del_srv = QPushButton("删除自定义私服")
        self.btn_del_srv.setObjectName("MiniBtn")
        self.btn_del_srv.clicked.connect(self._on_delete_server)
        bot.addWidget(self.btn_del_srv)
        bot.addStretch()

        btn_save = QPushButton("💾 保存私服配置")
        btn_save.setObjectName("PrimaryBtn")
        btn_save.clicked.connect(self._on_save_server)
        btn_close = QPushButton("关闭")
        btn_close.setObjectName("MiniBtn")
        btn_close.clicked.connect(self.accept)
        bot.addWidget(btn_save)
        bot.addWidget(btn_close)
        lay.addLayout(bot)

    def _reload_server_combo(self, select_id: str = "") -> None:
        self.cb_servers.blockSignals(True)
        self.cb_servers.clear()
        for s in self._registry.list_servers():
            tag = "内置" if s.builtin else "扩展"
            self.cb_servers.addItem(f"[{tag}] {s.name} ({s.package_name})", s.server_id)
        self.cb_servers.blockSignals(False)
        if select_id:
            idx = self.cb_servers.findData(select_id)
            if idx >= 0:
                self.cb_servers.setCurrentIndex(idx)
        self._on_server_picked()

    def _on_server_picked(self) -> None:
        sid = str(self.cb_servers.currentData() or "")
        srv = self._registry.get_server(sid)
        if srv is None:
            return
        self.ed_id.setText(srv.server_id)
        self.ed_id.setReadOnly(srv.builtin)
        self.ed_name.setText(srv.name)
        self.ed_pkg.setText(srv.package_name)
        self.ed_comp.setText(srv.launcher_component)
        self.sp_quota.setValue(srv.daily_match_quota)
        self.ed_drops.setText(srv.drop_summary)
        self.btn_del_srv.setEnabled(not srv.builtin)

        enabled_keys = {r.key for r in srv.required_equipments if r.enabled}
        self.chk_chalice.setChecked("forbidden_blood_chalice" in enabled_keys)
        self.chk_handheld.setChecked("handheld_weapon" in enabled_keys)
        self.chk_monocle.setChecked("monocle_lens" in enabled_keys)
        self.chk_azure.setChecked("azure_star" in enabled_keys)

        std_keys = {"forbidden_blood_chalice", "handheld_weapon", "monocle_lens", "azure_star"}
        self._custom_rules = [r for r in srv.required_equipments if r.key not in std_keys]
        self._refresh_custom_label()

    def _refresh_custom_label(self) -> None:
        if not self._custom_rules:
            self.lbl_custom_eq.setText("附加新服专属装备模板：无")
        else:
            names = "、".join(r.label for r in self._custom_rules)
            self.lbl_custom_eq.setText(f"附加新服专属装备模板：{names}")

    def _on_new_server(self) -> None:
        self.ed_id.setReadOnly(False)
        self.ed_id.setText(f"custom_tnt_{len(self._registry.list_servers()) + 1}")
        self.ed_name.clear()
        self.ed_pkg.clear()
        self.ed_comp.clear()
        self.sp_quota.setValue(15)
        self.ed_drops.setText("每日 15 镜片")
        self.chk_chalice.setChecked(True)
        self.chk_handheld.setChecked(True)
        self.chk_monocle.setChecked(True)
        self.chk_azure.setChecked(False)
        self._custom_rules = []
        self._refresh_custom_label()
        self.btn_del_srv.setEnabled(False)

    def _on_use_scanned_pkg(self) -> None:
        pkg = str(self.cb_unreg.currentData() or "").strip()
        if pkg:
            self._on_new_server()
            self.ed_pkg.setText(pkg)
            short = pkg.split(".")[-1]
            self.ed_id.setText(f"srv_{short}")
            self.ed_name.setText(f"新私服 ({short})")

    def _on_import_custom_equip_png(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择新服专属装备小图标 (PNG)",
            str(get_app_dir()),
            "PNG 图像 (*.png)",
        )
        if not path:
            return
        src = Path(path)
        sid = self.ed_id.text().strip() or "custom"
        data_dir = get_user_data_dir()
        dst_dir = data_dir / "automation_templates" / sid
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / src.name
        shutil.copyfile(src, dst)
        rel = str(dst.relative_to(data_dir)).replace("\\", "/")
        key = f"custom_{src.stem}"
        self._custom_rules.append(
            EquipmentRule(key=key, label=src.stem, slot_category="equipment", enabled=True, template_relpath=rel)
        )
        self._refresh_custom_label()

    def _on_save_server(self) -> None:
        sid = self.ed_id.text().strip()
        name = self.ed_name.text().strip()
        pkg = self.ed_pkg.text().strip()
        if not sid or not name or not pkg:
            QMessageBox.warning(self, "提示", "私服标识ID、名称与 Android 包名均不能为空。")
            return

        existing = self._registry.get_server(sid)
        rules: List[EquipmentRule] = []
        if self.chk_chalice.isChecked():
            rules.append(
                EquipmentRule(
                    key="forbidden_blood_chalice",
                    label="禁忌血杯（扣血宝物）",
                    slot_category="talisman",
                    enabled=True,
                    template_relpath="assets/templates/common/chalice_icon_raw.png",
                )
            )
        if self.chk_handheld.isChecked():
            rules.append(EquipmentRule(key="handheld_weapon", label="手持类武器（神枪手前置）", slot_category="weapon", enabled=True))
        if self.chk_monocle.isChecked():
            rules.append(EquipmentRule(key="monocle_lens", label="镜片（对局掉落装）", slot_category="equipment", enabled=True))
        if self.chk_azure.isChecked():
            rules.append(EquipmentRule(key="azure_star", label="蔚蓝之星（专属掉落装）", slot_category="equipment", enabled=True))
        rules.extend(self._custom_rules)

        manifest = ServerManifest(
            server_id=sid,
            name=name,
            package_name=pkg,
            launcher_component=self.ed_comp.text().strip(),
            daily_match_quota=int(self.sp_quota.value()),
            drop_summary=self.ed_drops.text().strip(),
            physics_profile=existing.physics_profile if existing else "TNT 原版标准 · 2.5风=1° (1屏=12距)",
            login_layout=existing.login_layout if existing else ServerLoginLayout(),
            nav_layout=existing.nav_layout if existing else ServerNavLayout(),
            required_equipments=rules,
            builtin=existing.builtin if existing else False,
        )
        self._registry.upsert_server(manifest)
        self._registry.save()
        self._reload_server_combo(select_id=sid)

    def _on_delete_server(self) -> None:
        sid = self.ed_id.text().strip()
        if self._registry.delete_server(sid):
            self._registry.save()
            self._reload_server_combo()


class BatchQueueDialog(QDialog):
    """Build a multi-account sequential rotation queue or multi-instance concurrent execution batch."""

    def __init__(
        self,
        registry: ServerRegistry,
        vault: AccountVault,
        *,
        instances: Optional[List[EmulatorInstance]] = None,
        concurrent_default: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("多开并发 / 多账号轮刷任务队列")
        self.resize(680, 480)
        self._registry = registry
        self._vault = vault
        self._instances = list(instances or [])
        self.start_requested: bool = False

        self._build_ui(concurrent_default)

    def _build_ui(self, concurrent_default: bool) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        desc = QLabel(
            "说明：同一模拟器实例内的多个账号会自动按顺序切号轮刷；分配到不同模拟器实例的任务可勾选【多开同时并发运行】。"
        )
        desc.setStyleSheet("color: #334155; font-size: 11px;")
        desc.setWordWrap(True)
        lay.addWidget(desc)

        quick_bar = QHBoxLayout()
        btn_all_one = QPushButton("＋ 导入全部启用账号（单实例顺序轮刷）")
        btn_all_one.setObjectName("MiniBtn")
        btn_all_one.clicked.connect(lambda: self._populate_all_enabled_accounts(emulator_index=0))

        btn_spread = QPushButton("＋ 按多开实例自动分配账号")
        btn_spread.setObjectName("MiniBtn")
        btn_spread.clicked.connect(self._populate_spread_across_instances)

        btn_clear = QPushButton("清空队列")
        btn_clear.setObjectName("MiniBtn")
        btn_clear.clicked.connect(lambda: self.tbl.setRowCount(0))

        quick_bar.addWidget(btn_all_one)
        quick_bar.addWidget(btn_spread)
        quick_bar.addWidget(btn_clear)
        quick_bar.addStretch()
        lay.addLayout(quick_bar)

        self.tbl = QTableWidget(0, 4)
        self.tbl.setHorizontalHeaderLabels(["模拟器实例", "目标私服", "登录账号", "今日剩余"])
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.tbl.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        lay.addWidget(self.tbl, 1)

        # Manual single-row adder
        add_row = QHBoxLayout()
        self.cb_inst = QComboBox()
        if self._instances:
            for inst in self._instances:
                self.cb_inst.addItem(inst.display_label, inst.index)
        else:
            for idx in range(4):
                self.cb_inst.addItem(f"[{idx}] 雷电模拟器-{idx}", idx)

        self.cb_acc = QComboBox()
        for acc in self._vault.list_accounts():
            srv = self._registry.get_server(acc.server_id)
            sname = srv.name if srv else acc.server_id
            self.cb_acc.addItem(f"[{sname}] {acc.display_label}", acc.account_id)

        btn_add_one = QPushButton("加入队列")
        btn_add_one.setObjectName("MiniBtn")
        btn_add_one.clicked.connect(self._on_add_single_row)
        add_row.addWidget(self.cb_inst)
        add_row.addWidget(self.cb_acc, 1)
        add_row.addWidget(btn_add_one)
        lay.addLayout(add_row)

        bot = QHBoxLayout()
        self.chk_concurrent = QCheckBox("不同模拟器实例同时多开并发挂机")
        self.chk_concurrent.setChecked(concurrent_default)
        bot.addWidget(self.chk_concurrent)
        bot.addStretch()

        btn_run = QPushButton("▶ 立即启动队列")
        btn_run.setObjectName("PrimaryBtn")
        btn_run.clicked.connect(self._on_start_clicked)
        btn_cancel = QPushButton("取消")
        btn_cancel.setObjectName("MiniBtn")
        btn_cancel.clicked.connect(self.reject)
        bot.addWidget(btn_run)
        bot.addWidget(btn_cancel)
        lay.addLayout(bot)

    def _append_job_row(self, emulator_index: int, server_id: str, account_id: str) -> None:
        srv = self._registry.get_server(server_id)
        acc = self._vault.get_account(account_id)
        if srv is None or acc is None:
            return
        rem = self._vault.remaining_matches(server_id, acc.username, default_quota=srv.daily_match_quota)
        r = self.tbl.rowCount()
        self.tbl.insertRow(r)
        it0 = QTableWidgetItem(f"实例 [{emulator_index}]")
        it0.setData(Qt.ItemDataRole.UserRole, (int(emulator_index), server_id, account_id))
        self.tbl.setItem(r, 0, it0)
        self.tbl.setItem(r, 1, QTableWidgetItem(srv.name))
        self.tbl.setItem(r, 2, QTableWidgetItem(acc.display_label))
        self.tbl.setItem(r, 3, QTableWidgetItem(f"剩 {rem} 局"))

    def _populate_all_enabled_accounts(self, emulator_index: int = 0) -> None:
        self.tbl.setRowCount(0)
        for acc in self._vault.list_accounts():
            if acc.enabled:
                self._append_job_row(emulator_index, acc.server_id, acc.account_id)

    def _populate_spread_across_instances(self) -> None:
        self.tbl.setRowCount(0)
        inst_indices = [i.index for i in self._instances] if self._instances else [0, 1]
        if not inst_indices:
            inst_indices = [0]
        enabled_accs = [a for a in self._vault.list_accounts() if a.enabled]
        for i, acc in enumerate(enabled_accs):
            target_inst = inst_indices[i % len(inst_indices)]
            self._append_job_row(target_inst, acc.server_id, acc.account_id)

    def _on_add_single_row(self) -> None:
        emu_idx = int(self.cb_inst.currentData() or 0)
        aid = str(self.cb_acc.currentData() or "")
        acc = self._vault.get_account(aid)
        if acc is not None:
            self._append_job_row(emu_idx, acc.server_id, acc.account_id)

    def collect_jobs(self) -> List[AutomationJob]:
        jobs: List[AutomationJob] = []
        for r in range(self.tbl.rowCount()):
            it = self.tbl.item(r, 0)
            payload = it.data(Qt.ItemDataRole.UserRole) if it else None
            if isinstance(payload, tuple) and len(payload) == 3:
                jobs.append(AutomationJob(emulator_index=int(payload[0]), server_id=str(payload[1]), account_id=str(payload[2])))
        return jobs

    def _on_start_clicked(self) -> None:
        if self.tbl.rowCount() == 0:
            QMessageBox.warning(self, "提示", "队列为空，请先导入或添加至少一个挂机账号任务。")
            return
        self.start_requested = True
        self.accept()
