input =  [ 0 , 1 ]
output = [ 1, 0 ]

w1= 0
n = 0.1
epochs = 50
bias = 0

def activate( n):
    return 1 if (n > 0) else 0
    
for e in range(1, epochs+1):
    loss = 0
    
    for i in range(len(input)):
        pred = activate(w1*input[i] + bias)
        error = output[i] - pred
        loss += abs(error)
        w1 += error*n*input[i]
        bias += error*n
    print(f"epoch : {e+1}\tloss : {loss}")
    print(f"Updated weights \t w1 : {w1}\tBias : {bias}")
    if (loss == 0):
        print("loss convered")
        break
print("predict")

for i in input:
    print(f"{i}  -> {activate(w1*input[i] + bias)}")
        