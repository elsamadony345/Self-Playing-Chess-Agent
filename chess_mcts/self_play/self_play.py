import numpy as np # for log and sqrt
import chess

from ..mcts import MCTS


def selfPlay(policyValueNetwork):
    gameSamples = []
    board = chess.Board()

    while board.outcome(claim_draw=True) is None:
        policy = []
        moveProbabilityPair = []
        node = MCTS(board, policyValueNetwork)

        totalVisits = sum(edge.visitCount for edge in node.children)
        for edge in node.children:
            probability = edge.visitCount / totalVisits
            policy.append(probability)
            moveProbabilityPair.append((edge.move, probability))

        if len(board.move_stack) < 30:
            edgeMove = np.random.choice(len(node.children), p=policy)
        else:
            edgeMove = max(range(len(node.children)), key=lambda i: node.children[i].visitCount)


        gameSamples.append((board.copy(), moveProbabilityPair, board.turn))

        board.push(node.children[edgeMove].move)


    training_games = []
    winner = board.outcome(claim_draw=True).winner

    for (board, moveProbabilityPair, turn) in gameSamples:
        if winner is None:
            turn = 0

        elif winner == turn:
            turn = 1
        else:
            turn = -1

        training_games.append((board, moveProbabilityPair, turn))

    return training_games
