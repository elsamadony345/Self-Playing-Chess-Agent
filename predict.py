import torch
import chess 
from encoder import encode_board 
from move_encdoer import encode_move

def predict(model : torch.nn.Module , board : chess.Board):
    model.eval()
    with torch.no_grad():
        encoded_board = encode_board(board)
        encoded_board = encoded_board.unsqueeze(0)
        encoded_board = encoded_board.to(next(model.parameters()).device)
        policy , value = model(encoded_board)
        legal_moves = list(board.legal_moves)
        legal_indices = []
        for move in legal_moves:
            legal_indices.append(encode_move(move , board.turn))
        policy = policy[: , legal_indices]
        probabilties = torch.softmax(policy , dim=1)
        result  = dict(zip( legal_moves,probabilties[0].tolist()))
        return result , value.item()