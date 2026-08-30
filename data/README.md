# Data

AI Hub 원본 영상은 포함하지 않습니다. 다음과 같이 구성하는 것을 권장합니다.

```text
data/
├── clips/{train,val,test}/<category>/*.mp4
├── high_resolution/{images,labels}/{train,val,test}/...
├── low_resolution_1_8/{images,labels}/{train,val,test}/...
├── low_resolution_1_12/{images,labels}/{train,val,test}/...
└── low_resolution_1_16/{images,labels}/{train,val,test}/...
```

동일 원본 영상의 구간들이 서로 다른 split에 섞이지 않도록 원본 영상 단위로 분할하세요.

