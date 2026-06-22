我使用的编译器为Visual Studio 2022,由于需要使用到CUDA编程，所以需要你在本地安装CUDA，并配置相关环境，网络上的相关教程很多，这里不过多赘述。

整体的代码结构如下：

<img width="300" height="439" alt="image" src="https://github.com/user-attachments/assets/f1cefca7-1893-49ce-837d-03cb83087b0e" />

数据集的下载可通过如下python脚本下载（需要有pytorch框架）：


      import os
      from torchvision import datasets
      
      def main():
          # 设定图片导出的根目录
          output_root = r"E:\myCode\PythonCode\datasets\MNIST"   //更改下载到自己本地的文件夹
      
          print("正在检查/下载 MNIST 原始数据...")
          # 注意：这里我们故意不使用 transforms.ToTensor()
          # 这样读取出来的数据直接就是 PIL Image 对象，非常方便保存为 JPEG
          train_dataset = datasets.MNIST(root='./data', train=True, download=True)
          test_dataset = datasets.MNIST(root='./data', train=False, download=True)
      
          # 定义要遍历的数据集
          splits = [
              ("train", train_dataset),
              ("test", test_dataset)
          ]
      
          for split_name, dataset in splits:
              print(f"\n开始导出 {split_name} 集 (共 {len(dataset)} 张)...")
      
              for i in range(len(dataset)):
                  # 获取单张图片 (PIL Image 对象) 和它对应的标签
                  img, label = dataset[i]
      
                  # 建立类似 ./mnist_jpegs/train/5/ 的文件夹路径
                  label_dir = os.path.join(output_root, split_name, str(label))
                  os.makedirs(label_dir, exist_ok=True)
      
                  # 构造文件名，使用 5 位数字补零，例如：00001.jpg
                  filename = f"{i:05d}.jpg"
                  filepath = os.path.join(label_dir, filename)
      
                  # 直接保存为 JPEG 格式
                  img.save(filepath, "JPEG")
      
                  # 每导出 10000 张打印一次进度
                  if (i + 1) % 10000 == 0:
                      print(f"  已导出 {i + 1} / {len(dataset)} 张")
      
          print(f"\n--- 导出完毕！所有图片已保存在 {os.path.abspath(output_root)} 目录下 ---")
      
      if __name__ == '__main__':
          main()

或者不用下载，在我这个项目中已经有相关的数据集的二进制流：

训练集：train-images-idx3-ubyte,train-labels-idx1-ubyte

测试集：t10k-images-idx3-ubyte,t10k-labels-idx1-ubyte

我的训练结果如下：

<img width="555" height="191" alt="image" src="https://github.com/user-attachments/assets/b90086ca-a1c8-4cf3-89f0-b2c80853e7e2" />

