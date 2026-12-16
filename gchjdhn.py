x = ['a','b','c']
y = [1]

z = dict(zip(x, y*len(x)))
print(z)