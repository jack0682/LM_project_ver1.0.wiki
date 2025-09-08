# DDQN (Double Deep Q-Network) 완전 가이드

## 개요

**DDQN (Double Deep Q-Network)** 은 강화학습에서 Q-learning을 깊은 신경망으로 확장한 DQN의 개선된 버전으로, **과대평가 편향(overestimation bias)** 문제를 해결하기 위해 개발되었습니다.

- **발표년도**: 2015년 (DeepMind)
- **핵심 아이디어**: 행동 선택과 가치 평가를 분리하여 Q값 과대평가 방지
- **주요 개선점**: DQN 대비 더 안정적이고 정확한 학습

## 배경: DQN의 과대평가 문제

### DQN의 한계

전통적인 DQN은 다음과 같이 타깃값을 계산합니다:

```
Y_t^DQN = R_{t+1} + γ * max_a Q(S_{t+1}, a; θ^-)
```

여기서 문제는 **같은 네트워크**가 동시에:
1. 최적 행동을 선택 (`argmax_a`)
2. 해당 행동의 가치를 평가 (`Q값 계산`)

### 과대평가가 발생하는 이유

```python
# 예시: 실제 Q값이 모두 0이지만 노이즈로 인해
Q_values = [0.1, -0.1, 0.05, -0.05, 0.08]  # 노이즈가 포함된 추정값
max_Q = max(Q_values)  # 0.1 선택 → 과대평가!
```

**수학적 설명**:
- E[max(X₁, X₂, ..., Xₙ)] ≥ max(E[X₁], E[X₂], ..., E[Xₙ])
- 최댓값 연산자는 기댓값보다 항상 크거나 같은 값을 반환 (Jensen's inequality)

## DDQN 핵심 아이디어

### Double Q-learning 원리

**핵심**: 행동 선택과 가치 평가를 **다른 네트워크**로 분리

```
# DQN (문제 있음)
a* = argmax_a Q(s', a; θ^-)
Y_t = r + γ * Q(s', a*; θ^-)  ← 같은 네트워크 사용

# DDQN (해결책)
a* = argmax_a Q(s', a; θ)      ← 온라인 네트워크로 행동 선택
Y_t = r + γ * Q(s', a*; θ^-)   ← 타깃 네트워크로 가치 평가
```

### 핵심 수식

**DDQN 타깃값**:
```
Y_t^DDQN = R_{t+1} + γ * Q(S_{t+1}, argmax_a Q(S_{t+1}, a; θ_t); θ_t^-)
```

**기호 설명**:
- θ_t: 온라인 네트워크 (매 스텝 업데이트)
- θ_t^-: 타깃 네트워크 (주기적 업데이트)
- γ: 할인 인수 (discount factor)

## DDQN 알고리즘

### 전체 알고리즘 흐름

```python
def ddqn_algorithm():
    # 1. 초기화
    Q_online = create_network()   # 온라인 네트워크
    Q_target = copy(Q_online)     # 타깃 네트워크
    replay_buffer = ReplayBuffer()
    
    for episode in range(max_episodes):
        state = env.reset()
        
        while not done:
            # 2. 행동 선택 (ε-greedy)
            if random() < epsilon:
                action = random_action()
            else:
                action = argmax(Q_online(state))
            
            # 3. 환경 상호작용
            next_state, reward, done = env.step(action)
            replay_buffer.add((state, action, reward, next_state, done))
            
            # 4. 네트워크 학습
            if len(replay_buffer) > batch_size:
                batch = replay_buffer.sample(batch_size)
                
                # DDQN 타깃 계산
                next_actions = argmax(Q_online(next_states))  # 온라인으로 행동 선택
                next_q_values = Q_target(next_states)[next_actions]  # 타깃으로 평가
                targets = rewards + gamma * next_q_values * (1 - dones)
                
                # 손실 계산 및 업데이트
                current_q_values = Q_online(states)[actions]
                loss = mse_loss(current_q_values, targets)
                Q_online.backward(loss)
            
            # 5. 타깃 네트워크 업데이트
            if step % target_update_freq == 0:
                Q_target = copy(Q_online)
            
            state = next_state
```

### 상세 구현 단계

#### 1단계: 경험 수집
```python
# Experience tuple: (s, a, r, s', done)
experience = (current_state, action, reward, next_state, terminated)
replay_buffer.push(experience)
```

#### 2단계: 배치 샘플링
```python
batch = replay_buffer.sample(batch_size=64)
states, actions, rewards, next_states, dones = zip(*batch)
```

#### 3단계: DDQN 타깃 계산
```python
# 핵심 차이점: 행동 선택과 평가 분리
with torch.no_grad():
    # 온라인 네트워크로 다음 행동 선택
    next_actions = q_online(next_states).argmax(dim=1)
    
    # 타깃 네트워크로 선택된 행동의 Q값 평가
    next_q_values = q_target(next_states).gather(1, next_actions.unsqueeze(1))
    
    # 타깃값 계산
    targets = rewards + gamma * next_q_values.squeeze() * (1 - dones)
```

#### 4단계: 손실 계산 및 업데이트
```python
current_q_values = q_online(states).gather(1, actions.unsqueeze(1))
loss = F.mse_loss(current_q_values.squeeze(), targets)

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

## 실제 구현 코드

### 완전한 DDQN 구현

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque

class DQNNetwork(nn.Module):
    def __init__(self, state_size, action_size, hidden_size=256):
        super(DQNNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_size)
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

class DDQNAgent:
    def __init__(self, state_size, action_size, lr=1e-3):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=100000)
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01
        self.learning_rate = lr
        self.gamma = 0.99
        self.tau = 1e-3  # soft update parameter
        
        # 네트워크 초기화
        self.q_local = DQNNetwork(state_size, action_size)
        self.q_target = DQNNetwork(state_size, action_size)
        self.optimizer = optim.Adam(self.q_local.parameters(), lr=lr)
        
        # 타깃 네트워크를 로컬 네트워크와 동일하게 초기화
        self.hard_update(self.q_local, self.q_target)
    
    def hard_update(self, local_model, target_model):
        """타깃 네트워크를 로컬 네트워크로 완전 복사"""
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(local_param.data)
    
    def soft_update(self, local_model, target_model, tau):
        """타깃 네트워크를 부드럽게 업데이트"""
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau*local_param.data + (1.0-tau)*target_param.data)
    
    def remember(self, state, action, reward, next_state, done):
        """경험을 메모리에 저장"""
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state):
        """ε-greedy 정책으로 행동 선택"""
        if np.random.random() <= self.epsilon:
            return random.choice(np.arange(self.action_size))
        
        state = torch.FloatTensor(state).unsqueeze(0)
        q_values = self.q_local(state)
        return np.argmax(q_values.cpu().data.numpy())
    
    def replay(self, batch_size=64):
        """경험 리플레이로 네트워크 학습"""
        if len(self.memory) < batch_size:
            return
        
        # 배치 샘플링
        batch = random.sample(self.memory, batch_size)
        states = torch.FloatTensor([e[0] for e in batch])
        actions = torch.LongTensor([e[1] for e in batch])
        rewards = torch.FloatTensor([e[2] for e in batch])
        next_states = torch.FloatTensor([e[3] for e in batch])
        dones = torch.BoolTensor([e[4] for e in batch])
        
        # 현재 Q값 계산
        current_q_values = self.q_local(states).gather(1, actions.unsqueeze(1))
        
        # DDQN: 다음 상태에서의 행동을 온라인 네트워크로 선택
        next_actions = self.q_local(next_states).argmax(1).unsqueeze(1)
        
        # 선택된 행동의 Q값을 타깃 네트워크로 평가
        next_q_values = self.q_target(next_states).gather(1, next_actions).detach()
        
        # 타깃값 계산
        target_q_values = rewards.unsqueeze(1) + (self.gamma * next_q_values * (~dones).unsqueeze(1))
        
        # 손실 계산 및 역전파
        loss = nn.MSELoss()(current_q_values, target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # ε 감소
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        # 타깃 네트워크 소프트 업데이트
        self.soft_update(self.q_local, self.q_target, self.tau)

# 사용 예시
def train_ddqn(env, episodes=2000):
    agent = DDQNAgent(state_size=8, action_size=4)
    scores = deque(maxlen=100)
    
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        
        while True:
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            
            if done:
                break
            
            # 학습
            agent.replay()
        
        scores.append(total_reward)
        
        if episode % 100 == 0:
            print(f'Episode {episode}, Average Score: {np.mean(scores):.2f}')
    
    return agent
```

## DQN vs DDQN 비교

### 성능 차이

| 측면 | DQN | DDQN |
|------|-----|------|
| **Q값 추정** | 과대평가 경향 | 더 정확한 추정 |
| **학습 안정성** | 불안정할 수 있음 | 더 안정적 |
| **수렴 속도** | 빠를 수 있음 | 조금 느릴 수 있음 |
| **최종 성능** | 좋음 | 더 좋음 |
| **복잡도** | 단순 | 약간 복잡 |

### 실제 성능 개선 예시

```python
# Atari 게임에서의 성능 비교 (논문 결과)
games = ['Breakout', 'Pong', 'Seaquest', 'BeamRider']
dqn_scores = [401, 21, 5286, 6846]
ddqn_scores = [418, 21, 15898, 13772]  # DDQN이 일관되게 더 높음
```

## 하이퍼파라미터 튜닝

### 주요 파라미터들

```python
# 네트워크 관련
learning_rate = 1e-3      # 학습률 (1e-4 ~ 1e-3)
hidden_size = [256, 512]  # 은닉층 크기

# 학습 관련  
gamma = 0.99              # 할인 인수 (0.95 ~ 0.99)
batch_size = 64           # 배치 크기 (32 ~ 128)
buffer_size = 100000      # 리플레이 버퍼 크기

# 탐험 관련
epsilon_start = 1.0       # 초기 탐험률
epsilon_end = 0.01        # 최종 탐험률  
epsilon_decay = 0.995     # 탐험률 감소율

# 타깃 네트워크 관련
tau = 1e-3               # 소프트 업데이트 비율
target_update_freq = 1000 # 하드 업데이트 주기
```

### 환경별 추천 설정

#### 연속 제어 환경
```python
learning_rate = 1e-4
gamma = 0.99
tau = 1e-3  # 소프트 업데이트 권장
```

#### 이산 행동 환경  
```python
learning_rate = 1e-3
gamma = 0.95
target_update_freq = 1000  # 하드 업데이트 가능
```

## 확장 및 개선 방법

### 1. Dueling DDQN

상태 가치와 행동 어드밴티지를 분리:

```python
class DuelingDQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DuelingDQN, self).__init__()
        self.feature_layer = nn.Sequential(
            nn.Linear(state_size, 256),
            nn.ReLU()
        )
        
        # 상태 가치 스트림
        self.value_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        # 어드밴티지 스트림  
        self.advantage_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_size)
        )
    
    def forward(self, x):
        features = self.feature_layer(x)
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        
        # Q = V + (A - mean(A))
        q_values = values + advantages - advantages.mean(dim=1, keepdim=True)
        return q_values
```

### 2. Prioritized Experience Replay

중요한 경험을 더 자주 학습:

```python
class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6):
        self.tree = SumTree(capacity)
        self.alpha = alpha
        self.max_priority = 1.0
    
    def push(self, transition):
        self.tree.add(self.max_priority, transition)
    
    def sample(self, batch_size, beta=0.4):
        batch = []
        indices = []
        priorities = []
        segment = self.tree.total() / batch_size
        
        for i in range(batch_size):
            a, b = segment * i, segment * (i + 1)
            s = random.uniform(a, b)
            idx, priority, data = self.tree.get(s)
            
            batch.append(data)
            indices.append(idx)
            priorities.append(priority)
        
        # 중요도 샘플링 가중치 계산
        sampling_probabilities = np.array(priorities) / self.tree.total()
        is_weights = np.power(sampling_probabilities * len(self.tree), -beta)
        is_weights /= is_weights.max()
        
        return batch, indices, is_weights
    
    def update_priorities(self, indices, priorities):
        for idx, priority in zip(indices, priorities):
            self.tree.update(idx, priority)
            self.max_priority = max(self.max_priority, priority)
```

### 3. Multi-step Learning

n-스텝 리턴 사용:

```python
def compute_n_step_return(rewards, next_q_value, gamma, n):
    """n-스텝 리턴 계산"""
    n_step_return = 0
    for i in range(n):
        n_step_return += (gamma ** i) * rewards[i]
    n_step_return += (gamma ** n) * next_q_value
    return n_step_return
```

## 실전 적용 팁

### 디버깅 체크리스트

1. **Q값 모니터링**: Q값이 합리적인 범위인가?
2. **손실 추이**: 손실이 감소하고 있는가?
3. **탐험률**: 적절히 감소하고 있는가?
4. **타깃 업데이트**: 너무 자주/가끔 업데이트되는가?

### 일반적인 문제와 해결책

#### 문제 1: 학습이 불안정함
```python
# 해결책: 그래디언트 클리핑 추가
torch.nn.utils.clip_grad_norm_(self.q_local.parameters(), max_norm=1.0)
```

#### 문제 2: 과적합
```python
# 해결책: 드롭아웃 추가
self.fc1 = nn.Sequential(
    nn.Linear(state_size, 256),
    nn.ReLU(),
    nn.Dropout(0.2)
)
```

#### 문제 3: 수렴 속도 느림
```python
# 해결책: 학습률 스케줄러 사용
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.9)
```

## 마무리

DDQN은 DQN의 과대평가 문제를 효과적으로 해결하여 더 안정적이고 정확한 강화학습을 가능하게 합니다. 핵심은 **행동 선택과 가치 평가의 분리**이며, 이를 통해 Q값의 편향을 크게 줄일 수 있습니다.

실제 프로젝트에서 DDQN을 적용할 때는:
1. 환경 특성에 맞는 하이퍼파라미터 조정
2. 적절한 네트워크 아키텍처 선택  
3. 추가적인 기법들(Dueling, PER, Multi-step)과의 조합 고려

이러한 점들을 고려하면 DDQN으로 우수한 강화학습 성능을 달성할 수 있습니다.