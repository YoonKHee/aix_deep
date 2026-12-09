import sklearn                                          # 머신러닝 라이브러리(사이킷런) 불러오기
from sklearn.model_selection import train_test_split    # 데이터를 훈련용/검증용으로 나누는 함수
import matplotlib.pyplot as plt                         # 그래프·이미지 출력 도구, 줄여서 plt
import numpy as np                                      # 배열 계산 도구, 줄여서 np
from sklearn.model_selection import cross_validate      # 교차검증 함수 (지난 수업용, 지금은 안 씀)
from sklearn.linear_model import SGDClassifier          # 로지스틱 회귀 분류기 (지난 수업용, 지금은 안 씀)

import tensorflow as tf                                 # 딥러닝 라이브러리(텐서플로) 불러오기, 줄여서 tf
from tensorflow import keras                            # 텐서플로 안의 keras(모델을 쉽게 만드는 도구) 불러오기
#-----------------------------------------------------------------------------



# 1. 데이터 불러오기
# fashion_mnist: 옷 사진 7만 장 (훈련 6만 장 + 테스트 1만 장), 28x28 흑백 이미지
# train_data: 훈련 사진, train_label: 훈련 정답(0~9)
# test_data: 테스트 사진, test_label: 테스트 정답(0~9)
(train_data,train_label),(test_data,test_label) = keras.datasets.fashion_mnist.load_data()
#------------------------------------------------------------------------------------------------------------------------------
# print(len(train_data))     # 훈련 사진 개수 출력 → 60000
# print(len(test_data))      # 테스트 사진 개수 출력 → 10000


# 로지스틱 회귀모델 - 머신러닝,
# 딥러닝 - 사진,음성,영상,비정형화된 데이터 > 데이터 분석하는 용도로 사용

# print(train_data.shape)    # 훈련 데이터 모양 → (60000, 28, 28) : 6만 장, 가로 28, 세로 28
# print(test_data.shape)     # 테스트 데이터 모양 → (10000, 28, 28)


# 이미지 출력
fig,axs = plt.subplots(1,10,figsize =(10,10))   # 1줄에 10칸짜리 그림판 만들기 (fig: 전체 그림, axs: 칸 10개)
for i in range(10):                             # 0번부터 9번까지 10번 반복
    axs[i].imshow(train_data[i],cmap='gray_r')  # i번째 칸에 i번째 사진 그리기 (gray_r: 흰 배경에 검은 옷)
    axs[i].axis('off')                          # 칸 주변의 눈금(축) 숨기기
plt.show()                                      # 그림 창 띄우기

# 결과값
# print(train_label[i] for i in range(10))     # 이렇게 쓰면 값이 아니라 <generator object>가 출력됨
# print(train_label[:10])                      # 정답 앞 10개를 리스트 형태로 출력 → [9 0 0 3 0 2 7 2 5 5]

for i in range(10):                     # 0번부터 9번까지 10번 반복
    print(train_label[i],end=' ')       # i번째 정답 출력, end=' ' → 줄을 바꾸지 않고 띄어쓰기로 이어서 출력


# 2. 정규화
# 로지스틱 회귀 - 정규화 작업
# 0~255 색상으로 되어있음 → 255로 나눠서 0~1 사이 값으로 바꿈 (학습이 더 잘 됨)
train_scaled = train_data / 255

# 3. 2차원 배열을 1차원 형태로 변경
# 60000장 28픽셀 x 28픽셀 : 2차원 형태 (아직 분리 전이라 60000장)
# 60000장 784픽셀 : 1차원 형태로 변경 (28 x 28 = 784)
train_scaled = train_scaled.reshape(-1,784)   # -1: 장 수는 알아서 계산, 784: 한 장을 784칸 한 줄로 펼침
print('-'*45)                                 # 구분선 출력 (- 를 45번)
print(train_scaled.shape)                     # 바뀐 모양 확인 → (60000, 784)


# 4. 훈련데이터, 검증데이터 분리
# test_size=0.2 → 20%는 검증용(12000장), 80%는 훈련용(48000장)
# random_state=42 → 매번 같은 방식으로 섞이게 고정 (실행할 때마다 결과가 같게)
train_scaled,val_scaled,train_label,val_label = train_test_split(train_scaled,train_label,test_size=0.2,random_state=42)


#----------------------------------------------------------------------------------------------------------------------------------
# 5. 딥러닝 dense층 구성
# keras 기본 층 : Dense (입력 784개가 출력 10개와 모두 연결되는 층)
# 10 → 출력 10개 (0~9, 옷 종류 10가지)
# activation='softmax' → 10개 출력을 확률로 바꿈 (합계 1, 가장 큰 값이 예측 정답)
# input_shape=(784,) → 입력 한 개가 784칸이라는 뜻 (노란 경고가 떠도 실행에는 문제없음)
dense = keras.layers.Dense(10,activation='softmax',input_shape=(784,))

# 6. 모델생성
# model = keras.Sequential(dense)    # [기존] 층을 그냥 넣으면 Keras 3에서 에러
model = keras.Sequential([dense])    # [수정] 층을 리스트[ ]로 넣기 (Sequential: 층을 순서대로 쌓는 모델)

# 정답이 0,1,2,...9 정수 그대로라서 sparse_categorical_crossentropy 사용 (원핫인코딩 필요 없음)
# 원핫인코딩(0000000010 형태)이 필요한 건 categorical_crossentropy를 쓸 때
# model.compile(loss='sparse_categorical_crossentropy',metrics = 'accuracy')     # [기존] 문자열이라 Keras 3에서 에러
model.compile(loss='sparse_categorical_crossentropy',metrics = ['accuracy'])     # [수정] metrics를 리스트[ ]로 넣기
# compile: 모델 학습 방법 설정
#   loss: 손실함수 (예측이 정답과 얼마나 틀렸는지 계산하는 방법)
#   metrics: 학습 중에 보여줄 평가지표 (accuracy = 정확도)

print(train_label[:10])    # 분리 후 훈련 정답 앞 10개 출력 (섞였기 때문에 위에서 본 값과 다름)