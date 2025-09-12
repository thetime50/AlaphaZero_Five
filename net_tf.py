import tensorflow as tf
from tensorflow.keras import layers, Model
import numpy as np
import math
import random
import json
from Game import Game
from MCTS.Tree import Node

use_noise = True

class ResidualBlock(layers.Layer):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.channels = channels

    def call(self, x):
        identity = x
        x = layers.Conv2D(self.channels, kernel_size=3, padding='same', use_bias=False)(x)
        out = layers.BatchNormalization()(x)
        out += identity
        return tf.nn.relu(out)

class Alpha0_Module(Model):
    def __init__(self):
        super(Alpha0_Module, self).__init__()
        # self.device = '/GPU:0' if tf.config.list_physical_devices('GPU') else '/CPU:0'

        # 优化器和损失函数
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
        self.loss_fn = tf.keras.losses.MeanSquaredError()

        self.buffers = []
        self.buffersize = 50000
        self.bufferpointer = 0

        # 加载模型权重
        try:
            # 先构建模型变量
            self.build((None,Game.size,Game.size,2))
            self.load_weights("model.h5")
            print("成功加载模型")
        except Exception as e:
            print(f"未加载模型权重, 原因: {e}")

        # 加载数据
        try:
            for i in range(1, 2):
                path = f"data/d{i}.json"
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.buffers.extend(data)

            self.bufferpointer = len(self.buffers)
            if len(self.buffers) >= self.buffersize:
                self.buffers = self.buffers[len(self.buffers) - self.buffersize:self.buffersize]
                self.bufferpointer = 0

            print(f"已加载{len(self.buffers)}条数据")
        except Exception as e:
            print(f"未加载数据, 原因: {e}")

    def call(self, x):
        # backbone
        x = layers.Conv2D(64, kernel_size=3, padding='same', activation='relu')(x)
        x = ResidualBlock(64)(x)
        x = layers.Conv2D(128, kernel_size=3, padding='same', activation='relu')(x)
        x = ResidualBlock(128)(x)

        # policy head
        p = layers.Conv2D(1, kernel_size=1)(x)
        policy_logits = layers.Flatten()(p)

        # value head
        v = layers.GlobalAveragePooling2D()(x)
        v = layers.Dense(128, activation='relu')(v)
        value = layers.Dense(1, activation='tanh')(v)

        return policy_logits, value

    def train_model(self, epochs: int):
        for epoch in range(epochs):
            batch = random.sample(self.buffers, min(128, len(self.buffers)))
            states, target_policies, target_values = [], [], []

            n = int(random.random() * 3)
            n1 = random.random()
            
            for data in batch:
                state = np.array(data["state"], dtype=np.float32)
                policy = np.array(data["search_rate"], dtype=np.float32)

                # 数据增强
                state = np.rot90(state, k=n, axes=(0,1))
                policy = np.rot90(policy, k=n, axes=(0, 1))
                if n1 < 0.5:
                    state = np.flip(state, axis=2)
                    policy = np.flip(policy, axis=1)

                states.append(state)
                target_policies.append(policy.flatten())
                target_values.append(data["win_rate"])

            states = np.array(states)
            target_policies = np.array(target_policies)
            target_values = np.array(target_values).reshape(-1, 1)

            # 训练步骤
            with tf.GradientTape() as tape:
                policy_logits, values = self(states, training=True)
                
                # 策略损失
                policy_loss = tf.reduce_mean(
                    -tf.reduce_sum(
                        target_policies * tf.nn.log_softmax(policy_logits, axis=1),
                        axis=1
                    )
                )
                
                # 价值损失
                value_loss = self.loss_fn(values, target_values)
                
                # 总损失
                loss = policy_loss + 0.4 * tf.cast(value_loss, tf.float32)

            # 反向传播
            gradients = tape.gradient(loss, self.trainable_variables)
            self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))

            if epoch % 200 == 0:
                print(f"Epoch: {epoch}, Loss: {loss.numpy():.4f}, "
                      f"Policy: {policy_loss.numpy():.4f}, Value: {value_loss.numpy():.4f}")

        # 保存模型
        self.save_weights("model.h5")
        print("模型已保存")

    def add_buffer(self, data):
        if len(self.buffers) < self.buffersize:
            self.buffers.append(data)
        else:
            self.buffers[self.bufferpointer] = data
            self.bufferpointer = (self.bufferpointer + 1) % self.buffersize

# 创建模型实例
model = Alpha0_Module()

class Alpha0_Node(Node):
    def __init__(self, i: int, j: int, sym: int, game: Game,board=None,policy_out=None,value_out=None):
        super().__init__()
        self.i, self.j, self.sym = i, j, sym
        self.game: Game = game.clone()
        self.end = 0  # 1输, 2平, 3赢
        self.model = model
        
        if board is not None:
            self.board = board
            self.game.p_num += 1
            self.end = self.game.check_down(self.i, self.j, 3 - self.sym)

        # 如果不是根节点，先把落子执行到棋盘
        elif self.i is not None:
            _, self.end = self.game.put(self.i, self.j, 3 - self.sym)
        
        if self.fnode is None:  # 祖宗节点只能单独计算
            state = self.game.get_state(self.sym)
            # state = np.expand_dims(state, axis=0)  # 添加批次维度
            
            self.policy_out, self.value_out = ([policy_out],[value_out]) if \
                    policy_out is not None and value_out is not None else self.model(state)
            self.policy_out = self.policy_out[0].numpy()
            self.value_out = self.value_out[0][0].numpy()
            
            # 屏蔽已有棋子的位置
            # for i in range(Game.size):
            #     for j in range(Game.size):
            #         if not self.game.board[i][j] == 0:
            #             self.policy_out[i * Game.size + j] = -1e9
            occupied_indices = np.flatnonzero(self.game.board != 0)
            self.policy_out[occupied_indices] = -1e9
            
            # 应用softmax
            self.policy_out = tf.nn.softmax(self.policy_out).numpy()

    def init_Nodes(self) -> int:
        if not self.end == 0:
            return 0
        if not len(self.nodes) == 0:
            return len(self.nodes)
        
        states = []
        # for i in range(Game.size):
        #     for j in range(Game.size):
        #         if self.game.board[i][j] == 0:
        #             node = Alpha0_Node(i, j, 3 - self.sym, self.game)
        #             node.fnode = self
        #             self.nodes.append(node)
        #             self.unsearch_nodes.append(node)

        #             if node.end == 1:  # 如果子节点赢了，证明这步棋赢了，没必要再探索
        #                 node.value_out = -1
        #                 self.end = 3
        #                 self.value_out = 1
        #                 return 0

        #             states.append(node.game.get_state(node.sym, False))
        empty_positions,boards,states_ = self.game.get_chile_states(3 - self.sym)
        policy_outs,value_outs = self.model(states_)
        for point,board,policy_out,value_out in zip(empty_positions,boards,policy_outs,value_outs):
            node = Alpha0_Node(point[0],point[1], 3 - self.sym, self.game,board,policy_out,value_out)
            node.fnode = self
            self.nodes.append(node)
            self.unsearch_nodes.append(node)

            if node.end == 1:  # 如果子节点赢了，证明这步棋赢了，没必要再探索
                node.value_out = -1
                self.end = 3
                self.value_out = 1
                return 0
            states.append(node.game.get_state(node.sym, False))

        
        if states:
            states = np.array(states)
            policy, value = self.model(states, training=False)
            
            # 创建掩码
            masks = []
            for node in self.nodes:
                mask = (node.game.board.flatten() != 0).astype(np.float32)
                masks.append(mask)
            masks = np.array(masks)
            
            # 应用掩码
            policy = policy.numpy()
            policy[masks.astype(bool)] = -1e9
            
            # 应用softmax
            policy = tf.nn.softmax(policy).numpy()
            value = value.numpy().flatten()
            
            for i in range(len(self.nodes)):
                self.nodes[i].policy_out = policy[i]
                self.nodes[i].value_out = float(value[i])
                self.nodes[i].cal_model_out()
        
        return len(self.nodes)

    def cal_model_out(self):
        if self.end == 1:  # 如果赢了肯定是上一次落子，也就是对于这个节点来说对方的颜色赢了，所以反馈为-1
            self.value_out = -1
        elif self.end == 2:
            self.value_out = 0
    
    def random_play(self) -> float:  # 对于父节点
        return self.value_out
 
    def get_node(self):
        win_rates = np.array([-n.get_win_rate() for n in self.nodes], dtype=np.float32)
        nums = np.array([n.num for n in self.nodes], dtype=np.float32)
        idxs = np.array([n.i * Game.size + n.j for n in self.nodes], dtype=np.int32)
        priors = self.policy_out[idxs]

        uct = win_rates + self.c * priors * math.sqrt(self.num) / (1.0 + nums)
        best_idx = np.argmax(uct)
        return self.nodes[best_idx]
    
    def get_action(self, tau: float = 1):
        counts = np.array([node.num for node in self.nodes], dtype=np.float32)

        if tau == 0:
            # 贪心：选择访问次数最多的
            idx = np.argmax(counts)
        else:
            # 温度采样
            probs = counts ** (1.0 / tau)
            probs /= probs.sum()
            idx = np.random.choice(len(self.nodes), p=probs)

        return self.nodes[idx]
    
    def __repr__(self):
        out = "\n"

        out += "子节点模型胜率:\n"
        win_rate = [[0.00 for _ in range(Game.size)] for _ in range(Game.size)]
        for node in self.nodes:
            win_rate[node.i][node.j] = -node.value_out
        for vec in win_rate:
            for i in vec:
                out += f"{i:.2f}  "
            out += "\n"  

        out += "子节点探索胜率:\n"
        win_rate = [[0.00 for _ in range(Game.size)] for _ in range(Game.size)]
        for node in self.nodes:
            win_rate[node.i][node.j] = -node.get_win_rate()
        for vec in win_rate:
            for i in vec:
                out += f"{i:.2f}  "
            out += "\n"  

        out += "子节点探索次数:\n"
        nums = [[0 for _ in range(Game.size)] for _ in range(Game.size)]
        for node in self.nodes:
            nums[node.i][node.j] = node.num
        for vec in nums:
            for i in vec:
                out += f"{i}  "
            out += "\n"  

        out += "\n"
        return out

if __name__ == "__main__":
    model.train_model(5000)