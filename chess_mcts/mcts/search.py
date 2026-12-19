import numpy as np # for log and sqrt

from .config import numOfSimulations, dirichletNoise, exploreRatio, c_base, c_init
from .tree import Node, Edge


def PUCT(node, edge):
    # Page 5 of AlphaZero's paper mentions this formula (it is not exactly PUCT, but a variant)
    c_puct = c_init + np.log((1 + node.visitCount + c_base) / c_base)
    # PUCT = Q + U
    Q = edge.getMeanActionValue()
    U = c_puct * edge.probability * (np.sqrt(node.visitCount) / (1 + edge.visitCount))
    return Q + U



def Select(node, edgePath):
    #for edge in node.children:
    #    choice = max(PUCT(edge), edge.move)
    edge = max(node.children, key = lambda edge : PUCT(node, edge))

    edgePath.append(edge)

    if edge.child is None:
        childBoard = node.board.copy()
        childBoard.push(edge.move)
        edge.child = Node(childBoard)

    return edge.child

def Expand(node, policy):
    for move, probability in policy.items(): # we loop over the policy vector output of the neural network and each probability
        edge = Edge(probability, move)
        node.children.append(edge)

def Evaluate(node, policyValueNetwork):
    # here i will just use the value network to estimate the value of this state.
    policy, value = policyValueNetwork(node.board)
    return policy, value



def Backpropagation(value, nodePath, edgePath):
    for edge in reversed(edgePath):
        value = -value
        edge.visitCount += 1
        edge.totalActionValue += value

    for node in nodePath:
        node.visitCount += 1

def checkFinished(node):
    outcome = node.board.outcome(claim_draw=True)

    if(outcome is None):
        return outcome

    winner = outcome.winner

    if winner is None:
        return 0

    if winner == node.board.turn:
        return 1

    elif(winner != node.board.turn):
        return -1

def MCTS(board, policyValueNetwork):
    root = Node(board.copy())
    for simulations in range(numOfSimulations):
        copyNode = root
        nodePath = [copyNode]
        edgePath = []

        while(copyNode.isExpanded()):
            copyNode = Select(copyNode, edgePath)
            nodePath.append(copyNode)

        terminalValue = checkFinished(copyNode)

        if(terminalValue is not None):
            value = terminalValue
        else:
            policy, value = Evaluate(copyNode, policyValueNetwork)
            Expand(copyNode, policy)
            if(copyNode is root):
                 addExplorationNoise(root)

        Backpropagation(value, nodePath, edgePath)

    return root


# we add exploration (Dirichlet) noise to root node to encourage exploring new actions
def addExplorationNoise(node):
    noise = np.random.dirichlet([dirichletNoise] * len(node.children)) # expects a 1D list
    for edge, noise in zip(node.children, noise):
        edge.probability = edge.probability * (1 - exploreRatio) + exploreRatio * noise
