import chess 

def encode_move(move: chess.Move , turn : bool):
    destination_square = move.to_square 
    starting_square = move.from_square
    if(not(turn)):
       destination_square = chess.square_mirror(destination_square)
       starting_square =chess.square_mirror(starting_square)
    if(move.promotion is not None):
        promotion_id = 5- move.promotion
        delta_f = destination_square %8 - starting_square % 8
        if(delta_f == 0  ):
            path_id = starting_square % 8 
        elif(delta_f == -1 ):
            path_id = starting_square % 8 + 8 
        elif(delta_f == 1):
            path_id = starting_square% 8 + 14
        
        index = 4096 + path_id * 4 + promotion_id
    else:     
        index =starting_square * 64 + destination_square
    return index 

def decode_move(index : int , turn : bool):
    if(index >= 4096):
        path_id = (index - 4096) //4 
        promotion_id = (index- 4096 ) % 4 
        promotion = 5- promotion_id
        if(path_id >= 0 and path_id <= 7):
            from_square = 6 * 8 + path_id
            to_square =  7* 8 + path_id
        elif(path_id >=8 and path_id <=14):
            from_square = 6 * 8 + (path_id-7)
            to_square =  7* 8 + (path_id -7 - 1) 
        elif(path_id >=15 and path_id <= 21):
            from_square = 6 * 8 + (path_id -15)
            to_square =  7* 8 + (path_id -15 + 1)
    else:
        from_square = index//64 
        to_square = index%64
        promotion = None
    if(not(turn)):
        to_square= chess.square_mirror(to_square)
        from_square =chess.square_mirror(from_square)    
    encoded_move = chess.Move(from_square=from_square , to_square=to_square, promotion=promotion)
    return encoded_move

#for testing onlyyyy (I wrote this comment I swear not AI)
m = chess.Move.from_uci("e7e8q")
print(m)
print(encode_move(m , False)) 
print(decode_move(encode_move(m , True) , True ) == m)