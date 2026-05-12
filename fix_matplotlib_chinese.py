import os
import sys
import matplotlib
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import platform
import shutil
import tempfile
from pathlib import Path

def fix_matplotlib_chinese():
    """
    通过直接修改matplotlib配置文件来解决中文显示问题
    """
    print("开始修复matplotlib中文显示问题...")
    
    # 获取matplotlib配置目录
    mpl_configdir = matplotlib.get_configdir()
    print(f"matplotlib配置目录: {mpl_configdir}")
    
    # 创建配置目录(如果不存在)
    if not os.path.exists(mpl_configdir):
        os.makedirs(mpl_configdir)
    
    # 寻找系统中的中文字体
    if platform.system() == 'Windows':
        # Windows系统常见中文字体路径
        potential_fonts = [
            # 微软雅黑
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\msyh.ttf",
            r"C:\Windows\Fonts\msyhbd.ttf",
            # 宋体
            r"C:\Windows\Fonts\simsun.ttc",
            r"C:\Windows\Fonts\simsun.ttf",
            # 黑体
            r"C:\Windows\Fonts\simhei.ttf",
        ]
    else:
        # Linux/Mac系统常见中文字体路径
        potential_fonts = [
            # 文泉驿
            "/usr/share/fonts/wenquanyi/wqy-zenhei.ttc",
            "/usr/share/fonts/wqy-zenhei/wqy-zenhei.ttc",
            # Noto Sans CJK
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttf",
            # Source Han Sans
            "/usr/share/fonts/source-han-sans/SourceHanSans-Regular.ttc",
        ]
    
    # 查找第一个存在的字体
    font_path = None
    for font in potential_fonts:
        if os.path.exists(font):
            font_path = font
            print(f"找到中文字体: {font}")
            break
    
    # 如果没有在默认位置找到字体，尝试使用fontManager查找
    if font_path is None:
        # 搜索包含关键字的字体
        keywords = ["msyh", "microsoft yahei", "微软雅黑", "simsun", "宋体", "simhei", "黑体", 
                    "wenquanyi", "wqy", "文泉驿", "noto sans cjk", "source han sans"]
        
        for font_file in fm.findSystemFonts():
            font_file_lower = font_file.lower()
            if any(keyword in font_file_lower for keyword in keywords):
                font_path = font_file
                print(f"找到中文字体: {font_file}")
                break
    
    if font_path is None:
        print("警告: 未找到中文字体，无法完成修复")
        return
    
    # 确保字体文件副本在matplotlib字体目录中
    mpl_fontdir = os.path.join(mpl_configdir, 'fonts', 'ttf')
    if not os.path.exists(mpl_fontdir):
        os.makedirs(mpl_fontdir, exist_ok=True)
    
    # 复制字体文件到matplotlib字体目录
    font_name = os.path.basename(font_path)
    target_font_path = os.path.join(mpl_fontdir, font_name)
    
    if not os.path.exists(target_font_path):
        try:
            shutil.copy2(font_path, target_font_path)
            print(f"已复制字体到matplotlib字体目录: {target_font_path}")
        except Exception as e:
            print(f"复制字体失败: {e}")
            # 如果无法复制到matplotlib目录，使用临时方案
            target_font_path = font_path
    
    # 获取字体属性
    try:
        font_prop = fm.FontProperties(fname=target_font_path)
        font_family = font_prop.get_name()
        print(f"字体名称: {font_family}")
    except:
        # 如果无法获取字体名称，使用通用名称
        if "msyh" in target_font_path.lower() or "yahei" in target_font_path.lower():
            font_family = "Microsoft YaHei"
        elif "simsun" in target_font_path.lower():
            font_family = "SimSun"
        elif "simhei" in target_font_path.lower():
            font_family = "SimHei"
        elif "wqy" in target_font_path.lower():
            font_family = "WenQuanYi Zen Hei"
        else:
            font_family = "sans-serif"
    
    # 创建matplotlibrc文件
    matplotlibrc_path = os.path.join(mpl_configdir, 'matplotlibrc')
    
    # 准备配置内容
    config_content = f"""
# Matplotlib配置文件 - 用于解决中文显示问题

# 设置字体
font.family         : sans-serif
font.sans-serif     : {font_family}, Arial, Helvetica, DejaVu Sans, Bitstream Vera Sans, sans-serif
axes.unicode_minus  : False  # 用来正常显示负号

# 设置DPI
figure.dpi          : 100
savefig.dpi         : 300

# 添加字体路径
examples.directory  : {mpl_fontdir}
"""
    
    # 备份原有配置文件
    if os.path.exists(matplotlibrc_path):
        backup_path = matplotlibrc_path + '.bak'
        try:
            shutil.copy2(matplotlibrc_path, backup_path)
            print(f"原配置文件已备份为: {backup_path}")
        except Exception as e:
            print(f"备份配置文件失败: {e}")
    
    # 写入新配置文件
    try:
        with open(matplotlibrc_path, 'w', encoding='utf-8') as f:
            f.write(config_content)
        print(f"已创建新的配置文件: {matplotlibrc_path}")
    except Exception as e:
        print(f"创建配置文件失败: {e}")
        return
    
    # 更新字体缓存
    print("更新字体缓存...")
    try:
        fm._rebuild()
        print("字体缓存更新成功")
    except:
        print("警告: 字体缓存更新失败，这可能不会影响解决方案")
    
    # 直接更新matplotlib配置
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = [font_family, 'Arial', 'Helvetica', 'DejaVu Sans', 'Bitstream Vera Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 测试字体
    print("测试中文字体...")
    plt.figure(figsize=(10, 6))
    x = np.linspace(0, 2*np.pi, 100)
    y = np.sin(x)
    plt.plot(x, y, 'r-', label='正弦函数')
    plt.title('matplotlib中文显示测试')
    plt.xlabel('横坐标 (X轴)')
    plt.ylabel('纵坐标 (Y轴)')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    
    # 保存测试图片
    test_image_path = os.path.join(os.getcwd(), 'chinese_font_test.png')
    plt.savefig(test_image_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"测试图片已保存到: {test_image_path}")
    print("\n修复完成！请重启Python环境或重新导入matplotlib以使配置生效")
    print("配置生效后，所有matplotlib图表都应正确显示中文")
    
    # 为visualization.py提供修复代码
    print("\n要在visualization.py中直接修复，请在文件开头添加以下代码:")
    print("-" * 60)
    print(f"""
import matplotlib
import matplotlib.font_manager as fm

# 直接设置中文字体
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['{font_family}', 'Arial', 'SimHei', 'SimSun', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 如果上述设置不起作用，尝试直接加载字体文件
try:
    chinese_font_path = r"{target_font_path.replace('\\', '\\\\')}"
    if os.path.exists(chinese_font_path):
        chinese_font = fm.FontProperties(fname=chinese_font_path)
        
        # 在Visualizer类中使用这个字体
        # self.font_prop = chinese_font
        
        # 或者直接在全局中应用
        matplotlib.rcParams['font.family'] = 'sans-serif'
        matplotlib.rcParams['font.sans-serif'] = [chinese_font.get_name()] + matplotlib.rcParams.get('font.sans-serif', [])
except Exception as e:
    print(f"加载中文字体文件失败: {{e}}")
""")
    print("-" * 60)
    
    return font_path, font_family

if __name__ == "__main__":
    print("=" * 60)
    print("Matplotlib中文显示问题修复工具")
    print("=" * 60)
    print(f"Python版本: {sys.version}")
    print(f"Matplotlib版本: {matplotlib.__version__}")
    print(f"操作系统: {platform.system()} {platform.version()}")
    print("=" * 60)
    
    font_path, font_family = fix_matplotlib_chinese()
    
    # 为用户提供直接使用的解决方案
    if font_path:
        print("\n立即在代码中使用的示例:")
        print("-" * 60)
        print(f"""
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 方法1: 使用字体名称
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['{font_family}', 'Arial'] + plt.rcParams.get('font.sans-serif', [])
plt.rcParams['axes.unicode_minus'] = False

# 方法2: 直接使用字体文件
chinese_font = fm.FontProperties(fname=r"{font_path.replace('\\', '\\\\')}")

# 创建图表
plt.figure(figsize=(10, 6))
plt.plot([1, 2, 3], [4, 5, 6], 'r-', label='数据线')
plt.title('中文标题', fontproperties=chinese_font)  # 使用方法2时需要
plt.xlabel('横坐标', fontproperties=chinese_font)   # 使用方法2时需要
plt.ylabel('纵坐标', fontproperties=chinese_font)   # 使用方法2时需要
plt.legend(prop=chinese_font)  # 使用方法2时需要
plt.grid(True)
plt.savefig('test.png', dpi=300, bbox_inches='tight')
plt.show()
"""
        )
        print("-" * 60) 