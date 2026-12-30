// 3D 모델 API 주소 만들기. 모델 ID 는 '/' 로 나뉜 폴더 경로라 부분마다 따로 인코딩한다.

// 모델 정보 주소.
//   인자: id: 모델 ID (예: "실험/run1")
//   반환: '/api/models/...' 주소
export const modelUrl = (id) => "/api/models/" + id.split("/").map(encodeURIComponent).join("/");

// 모델 파일 주소.
//   인자: id: 모델 ID, name: 파일 이름
//   반환: '/api/models/.../files/...' 주소
export const fileUrl = (id, name) => `${modelUrl(id)}/files/${encodeURIComponent(name)}`;
