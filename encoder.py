import chess 
import torch 

def encode_board( board: chess.Board): 
    tensor = torch.zeros([18 , 8 , 8 ] , dtype=torch.float32)
    if(not(board.turn)): 
        board = board.mirror()
    for square,piece in board.piece_map().items() : 
        if (not(piece.color)): 
            tensor[piece.piece_type +5 , chess.square_rank(square) , chess.square_file(square)] =1 
        else : 
            tensor[piece.piece_type -1 , chess.square_rank(square) , chess.square_file(square)] =1
    tensor[12] = board.has_kingside_castling_rights(chess.WHITE)
    tensor[13] = board.has_queenside_castling_rights(chess.WHITE)
    tensor[14] = board.has_kingside_castling_rights(chess.BLACK)
    tensor[15] = board.has_queenside_castling_rights(chess.BLACK)
    if(board.ep_square is not None): 
        square_row = board.ep_square //8  
        square_file = board.ep_square % 8  
        tensor[16 , square_row , square_file] = 1 
    tensor[17] = min(board.halfmove_clock/ 100 , 1 )
    return tensor 

print(encode_board(chess.Board()).shape)
print(encode_board(chess.Board()).sum())
print(encode_board(chess.Board())[:12].sum())