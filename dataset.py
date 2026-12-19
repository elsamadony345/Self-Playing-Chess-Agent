import torch
from encoder import encode_board
from move_encdoer import encode_move

class ChessDataset(torch.utils.data.Dataset):
    def __init__(self , samples):
        super().__init__()
        self.examples = samples 
    def __len__(self):
        return len(self.examples)
    def __getitem__(self, index):
        board , move_probability_pairs ,z = self.examples[index]
        encoded_board = encode_board(board)
        value = torch.tensor([z] , dtype=torch.float32)
        target_policy = torch.zeros([4184,])
        for x in move_probability_pairs:
            move , probability = x 
            encoded_move = encode_move(move , board.turn)
            target_policy[encoded_move] = probability
        return encoded_board , target_policy, value
        
