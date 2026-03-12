from gate import Model

input = [[ 0 , 0],
         [0 , 1 ],
         [1 , 0 ],
         [ 1, 1]]

output = [ 1, 0 , 0 , 0 ]

m = Model()
m.fit(input,output , 50 , 0.1)
m.predict(input)