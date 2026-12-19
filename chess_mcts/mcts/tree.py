class Node:
    def __init__(self, board):
        self.board = board
        self.visitCount = 0
        self.children = []

    def isExpanded(self):
        if(len(self.children) > 0):
            return True
        return False


class Edge:
    def __init__(self, probability, move):
        self.move = move
        self.child = None
        self.visitCount = 0 # this is N(s, a) in the paper which means number of visits to this edge
        self.totalActionValue = 0 # this is W(s, a) in the paper which means total action value from this state, if we average it W / N we get Q
        self.probability = probability # this is the probability of choosing this action by the policy network

    def getMeanActionValue(self): # this is the Q(s, a), we can also store it but just calculate it when we need it
        return self.totalActionValue / self.visitCount if self.visitCount != 0 else 0
