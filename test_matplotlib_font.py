import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import platform
import os

def list_available_fonts():
    """列出系统中可用的所有字体"""
    font_paths = fm.findSystemFonts()
    font_names = []
    for path in font_paths:
        try:
            font = fm.FontProperties(fname=path)
            font_names.append(font.get_name())
        except:
            pass
    
    return sorted(list(set(font_names)))

def find_chinese_fonts():
    """查找可能的中文字体"""
    chinese_font_keywords = [
        'chinese', 'simsun', 'simhei', 'microsoft yahei', 'msyh', 'yahei', 
        '微软雅黑', '黑体', '宋体', '仿宋', '楷体', '幼圆', '隶书',
        'wenquanyi', 'wqy', 'noto sans cjk', 'source han sans'
    ]
    
    fonts = list_available_fonts()
    chinese_fonts = []
    
    for font in fonts:
        for keyword in chinese_font_keywords:
            if keyword.lower() in font.lower():
                chinese_fonts.append(font)
                break
    
    return chinese_fonts

def test_chinese_font(font_name, save_path=None):
    """测试指定字体的中文显示效果"""
    plt.figure(figsize=(10, 6))
    
    # 备份当前字体设置
    original_font = plt.rcParams['font.family']
    
    try:
        # 设置字体
        plt.rcParams['font.family'] = font_name
        
        # 创建一些测试数据
        x = np.linspace(0, 2*np.pi, 100)
        y = np.sin(x)
        
        # 绘制带有中文标签的图形
        plt.plot(x, y, 'r-', label='正弦函数')
        plt.title(f'中文字体测试 - {font_name}')
        plt.xlabel('横坐标 (X)')
        plt.ylabel('纵坐标 (Y)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图像已保存到 {save_path}")
        else:
            plt.show()
            
    finally:
        # 恢复原始字体设置
        plt.rcParams['font.family'] = original_font
        plt.close()

def fix_font_issue():
    """修复matplotlib中文字体问题"""
    system = platform.system()
    
    # 创建保存图片的目录
    os.makedirs('./visualization/font_test', exist_ok=True)
    
    # 尝试配置Matplotlib字体
    if system == 'Windows':
        # Windows系统下的字体处理
        target_fonts = ['Microsoft YaHei', 'SimHei', 'SimSun', 'KaiTi', 'FangSong']
        
        # 检查字体是否存在
        chinese_fonts = find_chinese_fonts()
        print(f"找到的中文字体: {chinese_fonts}")
        
        font_found = False
        for font in target_fonts:
            for cf in chinese_fonts:
                if font.lower() in cf.lower():
                    print(f"使用Windows中文字体: {cf}")
                    # 测试该字体
                    test_chinese_font(cf, f'./visualization/font_test/{cf.replace(" ", "_")}_test.png')
                    
                    # 设置matplotlib全局字体
                    plt.rcParams['font.sans-serif'] = [cf] + plt.rcParams['font.sans-serif']
                    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
                    
                    font_found = True
                    break
            if font_found:
                break
        
        if not font_found:
            print("未找到合适的Windows中文字体，尝试使用FontProperties设置...")
            # 尝试使用FontProperties直接指定字体文件
            try:
                # 尝试找到Microsoft YaHei字体文件
                msyh_path = None
                for path in fm.findSystemFonts():
                    if 'msyh' in path.lower() or 'microsoft yahei' in path.lower():
                        msyh_path = path
                        break
                
                if msyh_path:
                    font_prop = fm.FontProperties(fname=msyh_path)
                    print(f"找到微软雅黑字体文件: {msyh_path}")
                    
                    # 创建一个测试图表
                    plt.figure(figsize=(10, 6))
                    x = np.linspace(0, 2*np.pi, 100)
                    y = np.sin(x)
                    plt.plot(x, y, 'r-', label='正弦函数')
                    plt.title('中文字体测试 - 直接指定字体文件', fontproperties=font_prop)
                    plt.xlabel('横坐标 (X)', fontproperties=font_prop)
                    plt.ylabel('纵坐标 (Y)', fontproperties=font_prop)
                    plt.legend(prop=font_prop)
                    plt.grid(True, alpha=0.3)
                    plt.savefig('./visualization/font_test/direct_font_test.png', dpi=300, bbox_inches='tight')
                    print("使用直接指定字体文件方式创建的测试图像已保存")
                else:
                    print("未找到微软雅黑字体文件")
            except Exception as e:
                print(f"直接指定字体文件时出错: {e}")
    
    else:
        # Linux/MacOS系统下的字体处理
        target_fonts = ['WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'Source Han Sans CN', 'Droid Sans Fallback']
        
        chinese_fonts = find_chinese_fonts()
        print(f"找到的中文字体: {chinese_fonts}")
        
        font_found = False
        for font in target_fonts:
            for cf in chinese_fonts:
                if font.lower() in cf.lower():
                    print(f"使用Linux/MacOS中文字体: {cf}")
                    # 测试该字体
                    test_chinese_font(cf, f'./visualization/font_test/{cf.replace(" ", "_")}_test.png')
                    
                    # 设置matplotlib全局字体
                    plt.rcParams['font.sans-serif'] = [cf] + plt.rcParams['font.sans-serif']
                    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
                    
                    font_found = True
                    break
            if font_found:
                break
    
    # 创建一个最终的测试图表
    plt.figure(figsize=(10, 6))
    
    # 创建一些测试数据
    x = np.linspace(0, 2*np.pi, 100)
    y = np.sin(x)
    
    # 绘制带有中文标签的图形
    plt.plot(x, y, 'r-', label='正弦函数')
    plt.title('最终中文字体测试')
    plt.xlabel('横坐标 (X)')
    plt.ylabel('纵坐标 (Y)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig('./visualization/font_test/final_test.png', dpi=300, bbox_inches='tight')
    print("最终测试图像已保存")
    
    # 生成修复字体问题的代码
    print("\n要解决matplotlib中文显示问题，请在visualization.py中添加以下代码：")
    print("-" * 50)
    if system == 'Windows':
        print("""
# 解决Windows下matplotlib中文显示问题
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun', 'Arial Unicode MS'] + plt.rcParams['font.sans-serif']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
        """)
    else:
        print("""
# 解决Linux/MacOS下matplotlib中文显示问题
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'Source Han Sans CN', 'Droid Sans Fallback'] + plt.rcParams['font.sans-serif']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
        """)
    print("-" * 50)

if __name__ == "__main__":
    print("=" * 50)
    print("Matplotlib中文字体测试工具")
    print("=" * 50)
    print(f"当前系统: {platform.system()} {platform.version()}")
    print(f"Python版本: {platform.python_version()}")
    print(f"Matplotlib版本: {plt.matplotlib.__version__}")
    print("=" * 50)
    
    fix_font_issue() 