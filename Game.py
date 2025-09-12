# import torch
import numpy as np
import tensorflow as tf

vecs = [(1,0),(0,1),(1,1),(1,-1)]

class Game():
    size = 9  # 棋盘大小
    win_num = 5
   
    def __init__(self):
        self.p_num = 0  #已经下了几个棋子
        self.board = np.zeros((self.size,self.size))

    def put(self,i:int,j:int,sym:int) -> tuple[bool,int]:#第一个值是是否放置成功，第二个是是否胜利,0未完成1当前胜利2平局
        if not Game.legal_index(i,j) or not self.board[i][j] == 0:
            return False,0
        self.board[i][j] = sym
        self.p_num += 1

        for vec in vecs:
            num = 1
            ii = i+vec[0]
            jj = j+vec[1]
            while Game.legal_index(ii,jj) and self.board[ii][jj] == sym:
                num += 1
                ii += vec[0]
                jj += vec[1]

            ii = i-vec[0]
            jj = j-vec[1]
            while Game.legal_index(ii,jj) and self.board[ii][jj] == sym:
                num += 1
                ii -= vec[0]
                jj -= vec[1]
            
            if num >= Game.win_num:
                return True,1
        
        return (True,2) if self.p_num >= Game.size**2 else (True,0)
    
    def clone(self) -> "Game":
        g = Game()
        g.p_num = self.p_num
        g.board = np.copy(self.board)
        return g
    
    # def get_state(self,sym:int,flag=True) -> torch.tensor:     #二通道，自己，对手,sym是要取得状态的人的颜色,flag为是否添加批次
    #     out = torch.zeros(2, Game.size, Game.size,dtype=torch.float)
    #     for i in range(Game.size):
    #         for j in range(Game.size):
    #             p = self.board[i][j]
    #             if p == 0:
    #                continue 
    #             index = 0 if p == sym else 1
    #             out[index][i][j] = 1
    #     if flag:
    #         out = out.unsqueeze(0)
    #     return out
    
    # tf数据形状变一下
    def get_state(self, sym: int, flag=True) -> tf.Tensor:
        # 创建形状为 [Game.size, Game.size, 2] 的数组
        out = np.zeros((Game.size, Game.size, 2), dtype=np.float32)
        
        # 使用向量化操作替代循环
        board_array = self.board
        
        # 第一通道: 当前玩家的棋子位置
        out[:, :, 0] = (board_array == sym).astype(np.float32)
        
        # 第二通道: 对手的棋子位置
        out[:, :, 1] = (board_array == (3 - sym)).astype(np.float32)
        
        if flag:
            # 添加批次维度 [batch, height, width, channels]
            out = np.expand_dims(out, axis=0)
        
        return tf.convert_to_tensor(out, dtype=tf.float32)
    
    @staticmethod
    def legal_index(i:int,j:int)->bool:                #返回一个坐标是否合法
        return i < Game.size and i >= 0 and j >= 0 and j < Game.size
    
    def __repr__(self):
        out = "\n"
        for i in self.board:
            for j in i:
                out += f"{int(j)}"
            out+="\n"
        return out+"\n"
    