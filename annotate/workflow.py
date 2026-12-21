"""작업·검수 흐름: 사진 한 장의 상태와 누가 어떤 상태로 바꿀 수 있는지.

    작업 전 ─(시작)→ 작업 중 ─(검수 요청)→ 검수 요청 ─(1차 승인)→ 1차 검수 완료 ─(2차 승인)→ 완료
                         ↑                    │(반려)                     │(반려)
                         └──(다시 작업)── 반려 ←┴──────────────────────────┘

역할: worker(작업자), reviewer(검수자), admin(관리자 = 모든 동작 가능).
상태 전이 표(TRANSITIONS) 하나로 정하므로, 단계를 늘리거나 줄일 때는 표만 고치면 된다.

사람 구분 규칙 (enforce=True 일 때, 즉 로그인을 켜서 사람마다 이름이 다를 때만):
- 작업자 지정: 처음 고치거나 시작한 사람이 그 사진의 작업자가 된다. 다른 작업자는 고치거나 검수 요청할 수 없다
  (관리자는 예외, 관리자는 assign 으로 작업자를 바꾸거나 비울 수 있다).
- 자기 작업 승인 금지: 그 사진의 작업자는 1차·2차 승인을 할 수 없다 (관리자도 마찬가지).
- 1차·2차 분리: 1차 승인한 사람은 같은 사진의 2차 승인을 할 수 없다 (관리자도 마찬가지).
로그인을 끈 상태(모두 'local' 관리자 한 사람)에서는 이 규칙을 쓰지 않는다.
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
WORKER_ACTIONS = ("start", "submit")  # 작업자 지정 규칙이 걸리는 동작
APPROVE_ACTIONS = ("approve1", "approve2")  # 자기 작업 승인 금지 규칙이 걸리는 동작
EXTRA_ACTION_NAMES = {"assign": "작업자 지정"}  # 상태를 바꾸지 않는 동작의 화면 이름 (이력 표시용)


class WorkflowError(ValueError):
    """허용되지 않은 상태 변경 (상태가 맞지 않거나 역할 권한이 없을 때)."""


@dataclass
class Task:
    """사진 한 장의 작업 상태와 이력."""
    status: str = "new"  # 현재 상태 (STATES 의 키)
    assignee: str | None = None  # 작업자 (처음 저장·시작한 사람)
    history: list[dict[str, Any]] = field(default_factory=list)  # [{at, user, role, action, from, to, comment}]

    def last_approver(self) -> str | None:
        """마지막 검수 요청 뒤에 1차 승인한 사람 (없으면 None).

        반환:
            사용자 이름 또는 None.
        """
        for h in reversed(self.history):
            if h.get("action") == "approve1":
                return h.get("user")
            if h.get("action") in ("submit", "reject"):
                return None
        return None

    def people_block(self, action: str, user: str | None, role: str) -> str | None:
        """사람 구분 규칙에 걸리면 그 이유 (걸리지 않으면 None). 'edit' 은 라벨 저장.

        인자:
            action: 동작 이름 ('edit' = 라벨 저장).
            user: 사용자 이름 (None 이면 검사하지 않음).
            role: 역할.

        반환:
            막는 이유 문구 또는 None.
        """
        if user is None:
            return None
        if (action == "edit" or action in WORKER_ACTIONS) and self.assignee and user != self.assignee \
                and role != "admin":
            return f"'{self.assignee}' 님이 맡은 사진입니다 (관리자가 작업자를 바꿀 수 있습니다)."
        if action in APPROVE_ACTIONS and self.assignee and user == self.assignee:
            return "자기가 작업한 사진은 승인할 수 없습니다."
        if action == "approve2" and self.last_approver() == user:
            return "1차 승인한 사람은 2차 승인을 할 수 없습니다."
        return None

    def allowed_actions(self, role: str, user: str | None = None, enforce: bool = False) -> list[str]:
        """이 역할(과 사용자)이 지금 할 수 있는 동작.

        인자:
            role: 역할.
            user: 사용자 이름 (enforce 일 때 사람 구분 규칙에 쓴다).
            enforce: True 면 사람 구분 규칙도 적용한다.

        반환:
            동작 이름 목록.
        """
        return [a for a, (src, _dst, roles, _n) in TRANSITIONS.items() if self.status in src and role in roles
                and not (enforce and self.people_block(a, user, role))]

    def can_edit(self, role: str, user: str | None = None, enforce: bool = False) -> bool:
        """라벨을 고칠 수 있는지 (관리자는 언제나).

        인자:
            role: 역할.
            user: 사용자 이름 (enforce 일 때 작업자 지정 규칙에 쓴다).
            enforce: True 면 작업자 지정 규칙도 적용한다.

        반환:
            고칠 수 있으면 True.
        """
        if role == "admin":
            return True
        return self.status in EDITABLE_STATES and not (enforce and self.people_block("edit", user, role))

    def apply(self, action: str, user: str, role: str, comment: str = "", enforce: bool = False) -> str:
        """동작을 적용해서 상태를 바꾸고 이력을 남긴다.

        인자:
            action: 동작 이름 (TRANSITIONS 의 키).
            user: 사용자 이름.
            role: 역할.
            comment: 메모 (반려 이유 등). 반려는 메모가 꼭 필요.
            enforce: True 면 사람 구분 규칙(작업자 지정, 자기 작업 승인 금지, 1차·2차 분리)도 적용한다.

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
        reason = self.people_block(action, user, role) if enforce else None
        if reason:
            raise WorkflowError(reason)
        if action in ("start", "submit") and not self.assignee:
            self.assignee = user
        self.history.append({"at": dt.datetime.now().isoformat(timespec="seconds"), "user": user, "role": role,
                             "action": action, "from": self.status, "to": dst, "comment": comment.strip()})
        self.status = dst
        return dst

    def note_edit(self, user: str, role: str, enforce: bool = False) -> None:
        """라벨을 저장했을 때: 작업 전이면 작업 중으로 바꾸고 작업자를 기록한다.

        인자:
            user: 사용자 이름.
            role: 역할.
            enforce: True 면 작업자 지정 규칙도 적용한다 (다른 사람이 맡은 사진은 못 고침).

        예외:
            WorkflowError: 지금 상태에서 고칠 수 없거나 다른 사람이 맡은 사진일 때.
        """
        if not self.can_edit(role):
            raise WorkflowError(f"'{STATES[self.status]}' 상태의 라벨은 고칠 수 없습니다 (반려된 뒤에 고칩니다).")
        reason = self.people_block("edit", user, role) if enforce else None
        if reason:
            raise WorkflowError(reason)
        if self.status in ("new", "rejected"):   # 처음 고치면(또는 반려 뒤 고치면) 작업 중으로
            self.history.append({"at": dt.datetime.now().isoformat(timespec="seconds"), "user": user, "role": role,
                                 "action": "start", "from": self.status, "to": "in_progress", "comment": ""})
            self.status = "in_progress"
        self.assignee = self.assignee or user

    def assign(self, assignee: str | None, user: str, role: str) -> None:
        """작업자를 바꾸거나 비운다 (관리자만). 상태는 그대로 두고 이력만 남긴다.

        인자:
            assignee: 새 작업자 이름 (None 또는 '' = 비우기).
            user: 바꾸는 사람.
            role: 바꾸는 사람의 역할.

        예외:
            WorkflowError: 관리자가 아닐 때.
        """
        if role != "admin":
            raise WorkflowError("작업자는 관리자만 바꿀 수 있습니다.")
        new = assignee or None
        self.history.append({"at": dt.datetime.now().isoformat(timespec="seconds"), "user": user, "role": role,
                             "action": "assign", "from": self.status, "to": self.status,
                             "comment": f"{self.assignee or '(없음)'} → {new or '(없음)'}"})
        self.assignee = new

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
