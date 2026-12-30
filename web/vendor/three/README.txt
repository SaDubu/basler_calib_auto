three.js 0.188.0 (MIT, LICENSE 참고). npm 패키지 three 의 파일을 고치지 않고 복사했다.
web/index.html 의 importmap 이 "three" 와 "three/addons/" 를 이 폴더로 연결한다.
올릴 때는 같은 버전의 build/three.module.js, build/three.core.js 와 examples/jsm 의 아래 파일을 함께 바꾼다.
  addons/loaders/GLTFLoader.js, addons/controls/OrbitControls.js, addons/utils/BufferGeometryUtils.js, addons/utils/SkeletonUtils.js
