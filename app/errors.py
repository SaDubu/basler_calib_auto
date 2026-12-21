"""웹 서비스들이 함께 쓰는 오류 종류 (웹 API 에서 HTTP 상태로 바뀐다, app/web_responses.call_service)."""


class ServiceError(Exception):
    """웹 API 에서 400 으로 돌려줄 오류."""


class ConfirmRequired(ServiceError):
    """사용자 확인이 필요한 동작 (웹 API 에서 409). 같은 요청을 force=True 로 다시 보내면 진행한다."""


class ConflictError(ServiceError):
    """연 뒤에 다른 사람이 먼저 바꿔서 저장을 거절할 때 (웹 API 에서 409). 다시 불러온 뒤 고친다."""
