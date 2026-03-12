n = int(input())

for i in range(2,n+1):
    def f(j):
        for k in range(2,j):
            if (j%k == 0):
                return
        print(j,end="\t")
    f(i)
