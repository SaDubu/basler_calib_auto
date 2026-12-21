"""작업·검수 흐름: 사진 한 장의 상태와 누가 어떤 상태로 바꿀 수 있는지.

    작업 전 ─(시작)→ 작업 중 ─(검수 요청)→ 검수 요청 ─(1차 승인)→ 1차 검수 완료 ─(2차 승인)→ 완료
                         ↑                    │(반려)                     │(반려)
                         └──(다시 작업)── 반려 ←┴──────────────────────────┘

역할: worker(작업자), reviewer(검수자), admin(관리자 = 모든 동작 가능).
상태 전이 표(TRANSITIONS) 하나로 정하므로, 단계를 늘리거나 줄일 때는 표만 고치면 된다.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any

# 상태 이름 → 화면 이름
STATES: dict[str, str] = {
    "new": "작업 전", "in_progress": "작업 중", "submitted": "검수 요청",
    "reviewed": "1차 검수 완료", "done": "완료", "rejected": "반려",
}
ROLES = ("worker", "reviewer", "admin")  # 역할
ROLE_NAMES = {"worker": "작업자", "reviewer": "검수자", "admin": "관리자"}

# 동작 → (가능한 현재 상태들, 다음 상태, 할 수 있는 역할들, 화면 이름)
TRANSITIONS: dict[str, tuple[tuple[str, ...], str, tuple[str, ...], str]] = {
    "start": (("new", "rejected"), "in_progress", ("worker", "admin"), "작업 시작"),
    "submit": (("new", "in_progress"), "submitted", ("worker", "admin"), "검수 요청"),
    "approve1": (("submitted",), "reviewed", ("reviewer", "admin"), "1차 승인"),
    "approve2": (("reviewed",), "done", ("reviewer", "admin"), "2차 승인"),
    "reject": (("submitted", "reviewed", "done"), "rejected", ("reviewer", "admin"), "반려"),
}
EDITABLE_STATES = ("new", "in_progress", "rejected")  # 라벨을 고칠 수 있는 상태 (검수 중·완료는 잠김)


class WorkflowError(ValueError):
    """허용되지 않은 상태 변경 (상태가 맞지 않거나 역할 권한이 없을 때)."""


@dataclass
class Task:
    """사진 한 장의 작업 상태와 이력."""
    status: str = "new"  # 현재 상태 (STATES 의 키)
    assignee: str | None = None  # 작업자 (처음 저장·시작한 사람)
    history: list[dict[str, Any]] = field(default_factory=list)  # [{at, user, role, action, from, to, comment}]

    def allowed_actions(self, role: str) -> list[str]:
        """이 역할이 지금 할 수 있는 동작.

        인자:
            role: 역할.

        반환:
            동작 이름 목록.
        """
        return [a for a, (src, _dst, roles, _n) in TRANSITIONS.items() if self.status in src and role in roles]

    def can_edit(self, role: str) -> bool:
        """라벨을 고칠 수 있는지 (관리자는 언제나).

        인자:
            role: 역할.

        반환:
            고칠 수 있으면 True.
        """
        return role == "admin" or self.status in EDITABLE_STATES

    def apply(self, action: str, user: str, role: str, comment: str = "") -> str:
        """동작을 적용해서 상태를 바꾸고 이력을 남긴다.

        인자:
            action: 동작 이름 (TRANSITIONS 의 키).
            user: 사용자 이름.
            role: 역할.
            comment: 메모 (반려 이유 등). 반려는 메모가 꼭 필요.

        반환:
            바뀐 상태.

        예외:
            WorkflowError: 모르는 동작, 지금 상태에서 불가, 역할 권한 없음, 반려 이유 없음.
        """
        if action not in TRANSITIONS:
            raise WorkflowError(f"모르는 동작입니다: {action}")
        src, dst, roles, name = TRANSITIONS[action]
        if role not in roles:
            raise WorkflowError(f"'{name}' 은(는) {', '.join(ROLE_NAMES[r] for r in roles)}만 할 수 있습니다.")
        if self.status not in src:
            raise WorkflowError(f"'{STATES.get(self.status, self.status)}' 상태에서는 '{name}' 을(를) 할 수 없습니다.")
        if action == "reject" and not comment.strip():
            raise WorkflowError("반려할 때는 이유를 적어 주세요.")
        if action in ("start", "submit") and not self.assignee:
            self.assignee = user
        self.history.append({"at": dt.datetime.now().isoformat(timespec="seconds"), "user": user, "role": role,
                             "action": action, "from": self.status, "to": dst, "comment": comment.strip()})
        self.status = dst
        return dst

    def note_edit(self, user: str, role: str) -> None:
        """라벨을 저장했을 때: 작업 전이면 작업 중으로 바꾸고 작업자를 기록한다.

        인자:
            user: 사용자 이름.
            role: 역할.

        예외:
            WorkflowError: 지금 상태에서 고칠 수 없을 때.
        """
        if not self.can_edit(role):
            raise WorkflowError(f"'{STATES[self.status]}' 상태의 라벨은 고칠 수 없습니다 (반려된 뒤에 고칩니다).")
        if self.status in ("new", "rejected"):   # 처음 고치면(또는 반려 뒤 고치면) 작업 중으로
            self.history.append({"at": dt.datetime.now().isoformat(timespec="seconds"), "user": user, "role": role,
                                 "action": "start", "from": self.status, "to": "in_progress", "comment": ""})
            self.status = "in_progress"
        self.assignee = self.assignee or user

    def to_dict(self) -> dict[str, Any]:
        """저장용 dict.

        반환:
            {status, assignee, history}.
        """
        return {"status": self.status, "assignee": self.assignee, "history": self.history}

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "Task":
        """dict 에서 만든다 (모르는 상태는 '작업 전').

        인자:
            d: 저장 dict (없으면 새 작업).

        반환:
            Task.
        """
        d = d or {}
        status = d.get("status") if d.get("status") in STATES else "new"
        return cls(status=status, assignee=d.get("assignee"), history=list(d.get("history") or []))
