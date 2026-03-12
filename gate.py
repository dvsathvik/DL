class Model:
    def __init__(self , a = 0,b  = 0,c = 0):
        self.w1 = a
        self.w2 = b
        self.bias = c
    
    def activate(self, n):
        return 1 if (n > 0) else 0
    
    def fit(self , input , output , epochs , learning_rate):
        assert(len(input) == len(output))
        assert(len(input[0]) == 2)
        print(f'Initial weight :- {self.w1} {self.w2} {self.bias}')
        for i in range(epochs):
            total_loss = 0
            
            for j in range(len(input)):
                pred = self.activate(input[j][0]*self.w1 + input[j][1]*self.w2 + self.bias)
                error = output[j] - pred
                
                total_loss += abs(error)
                
                self.w1 += learning_rate * error * input[j][0]
                self.w2 += learning_rate * error * input[j][1]
                self.bias += learning_rate * error 
                
                # print(f'updated weight :- {self.w1} {self.w2} {self.bias}')
            
            print(f"Epoch : {i+1}\t:\tLoss : {total_loss}")
            print(f'updated weight :- {self.w1} {self.w2} {self.bias}')
            if total_loss == 0:
                print("Loss = 0 Convergered")
                return
    
    def predict(self , input):
        for i in range(len(input)):
            pred = self.activate(input[i][0]*self.w1 + input[i][1]*self.w2 + self.bias)
            print(f"{input[i][0]} {input[i][1]} -> {pred}")