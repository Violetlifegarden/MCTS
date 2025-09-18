from __future__ import  print_function

import random
import numpy as np
from collections import deque
from Env import Board,Game
from MPlayer import MCTSPlayer
from PolicyValueNet import PolicyValueNet


#from mcts_alphazero import MCTSPlayer
#from policy_value_net_pytorch import PolicyValueNet
class TrainPipeline:
    def __init__(self,init_model=None):
        self.board_width = 8
        self.board_height = 8
        self.n_in_row = 5
        self.board = Board(width=self.board_width,height=self.board_height,
                           n_in_row=self.n_in_row)
        self.game = Game(self.board)
        #自我对弈相关参数
        self.temp = 1.0
        self.c_puct = 5
        self.n_playout = 400
        #训练更新相关参数
        self.learn_rate = 2e-3
        self.buffer_size = 10000
        self.batch_size = 512
        self.data_buffer = deque(maxlen=self.buffer_size)
        self.check_freq = 50
        self.game_batch_num = 30000 #训练更新的次数
        if init_model:
            self.policy_value_net = PolicyValueNet(
                self.board_width,self.board_height,
                model_file = init_model
            )
        else:
            self.policy_value_net = PolicyValueNet(
                self.board_width,self.board_height
            )

        self.mcts_player = MCTSPlayer(
            self.policy_value_net.policy_value_fn,
            c_puct = self.c_puct,
            n_playout = self.n_playout,
            is_selfplay = 1
        )
    def run(self):
        try:
            for i in range(self.game_batch_num):
                episode_len = self.collect_selfplay_data()
                if len(self.data_buffer)>self.batch_size:
                    loss,entropy = self.policy_update()
                    print({"batch i" : i+1,
                           "episode_len": episode_len,
                           "loss":loss,
                           "entropy":entropy})
                else:
                    print("batch i:{}","episode_len:{}".format(i+1,episode_len))
                if (i+1)% self.check_freq == 0:
                    self.policy_value_net.save_model('./current_policy_model')
        except KeyboardInterrupt:
            print('\nquit')

    def collect_selfplay_data(self):
        """collect self-play data for training"""
        winner,playdata = self.game.start_self_play(self.mcts_player,temp = self.temp)
        play_data = list(playdata)[:]
        episode_len  = len(play_data)
        #arqument the data
        play_data = self.get_equi_data(play_data)
        self.data_buffer.extend(play_data)
        return episode_len
    def get_equi_data(self,play_data):
        """play_data:[(state,mcts_prob,winner_z)]"""
        extend_data = []
        for state, mcts_prob, winner in play_data:
            # 将 mcts_prob reshape 为二维数组
            mcts_prob = mcts_prob.reshape(self.board_height, self.board_width)
            for i in [1, 2, 3, 4]:
                # 对二维数组进行旋转
                equi_state = np.array([np.rot90(s, i) for s in state])
                equi_mcts_prob = np.rot90(np.flipud(mcts_prob), i)
                extend_data.append((equi_state, np.flipud(equi_mcts_prob).flatten(), winner))
                # 翻转操作
                equi_state = np.array([np.fliplr(s) for s in equi_state])
                equi_mcts_prob = np.fliplr(equi_mcts_prob)
                extend_data.append((equi_state, np.flipud(equi_mcts_prob).flatten(), winner))
        return extend_data
    def policy_update(self):
        """update the policy-value net"""
        mini_batch = random.sample(self.data_buffer,self.batch_size)
        state_batch = [data[0] for data in mini_batch]
        mcts_probs_batch = [data[1] for data in mini_batch]
        winner_batch = [data[2] for data in mini_batch]
        loss,entropy = self.policy_value_net.train_step(
            state_batch,
            mcts_probs_batch,
            winner_batch,
            self.learn_rate
        )
        return loss,entropy

if __name__ == '__main__':
    train_pipeline = TrainPipeline()
    train_pipeline.run()