from gate import Model

input = [[ 0 , 0],
         [0 , 1 ],
         [1 , 0 ],
         [ 1, 1]]

output = [ 1, 0,0, 0]

def activate( n):
    return 1 if (n > 0) else 0
    
m = Model()
m.fit(input,output , 50 , 0.1)
m.predict(input)
mid1 = [0,0,0,0]
mid2 = [0,0,0,0]
mid3 = [0,0,0,0]
mid4 = [0,0,0,0]
for i in range(len(input)):
    a,b = input[i][0],input[i][1]
    
    mid1[i] = activate(a * m.w1 + b*m.w2 + m.bias)
    
    mid2[i] = activate(a * m.w1 + mid1[i]*m.w2 + m.bias)
    
    mid3[i] = activate(mid1[i] * m.w1 + b*m.w2 + m.bias)
    
    mid4[i] = activate(mid2[i] * m.w1 + mid3[i]*m.w2 + m.bias)
    print(f"Input : {a}  {b}\t{activate(mid4[i] * m.w1 + mid4[i]*m.w2 + m.bias)}")
    