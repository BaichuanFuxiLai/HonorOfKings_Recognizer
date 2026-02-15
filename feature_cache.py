"""
特征缓存模块
用于持久化保存特征向量，避免每次启动都重新提取
"""
import os
import pickle
import hashlib
import json
from datetime import datetime


class FeatureCache:
    """特征向量缓存管理器"""
    
    def __init__(self, cache_file, cache_version, db_dir):
        """
        初始化缓存管理器
        
        Args:
            cache_file: 缓存文件路径
            cache_version: 缓存版本号
            db_dir: 数据库目录
        """
        self.cache_file = cache_file
        self.cache_version = cache_version
        self.db_dir = db_dir
        self.cache_dir = os.path.dirname(cache_file)
        
        # 确保缓存目录存在
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)
    
    def _get_db_hash(self):
        """
        计算数据库文件夹的哈希值
        用于检测数据库是否发生变化
        
        Returns:
            数据库状态的哈希值
        """
        if not os.path.exists(self.db_dir):
            return None
        
        # 获取所有图片文件
        files = sorted([f for f in os.listdir(self.db_dir) 
                       if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
        
        # 计算文件列表和修改时间的哈希
        hash_md5 = hashlib.md5()
        
        for fname in files:
            # 文件名
            hash_md5.update(fname.encode('utf-8'))
            
            # 文件大小和修改时间
            fpath = os.path.join(self.db_dir, fname)
            stat = os.stat(fpath)
            hash_md5.update(str(stat.st_size).encode('utf-8'))
            hash_md5.update(str(stat.st_mtime).encode('utf-8'))
        
        return hash_md5.hexdigest()
    
    def load(self):
        """
        加载缓存
        
        Returns:
            (features_db, metadata) 或 (None, None) 如果缓存无效
        """
        if not os.path.exists(self.cache_file):
            print("[缓存] 缓存文件不存在，需要重新提取特征")
            return None, None
        
        try:
            with open(self.cache_file, 'rb') as f:
                cache_data = pickle.load(f)
            
            # 检查版本
            if cache_data.get('version') != self.cache_version:
                print(f"[缓存] 版本不匹配 (缓存: {cache_data.get('version')}, 当前: {self.cache_version})")
                return None, None
            
            # 检查数据库是否变化
            current_hash = self._get_db_hash()
            cached_hash = cache_data.get('db_hash')
            
            if current_hash != cached_hash:
                print("[缓存] 数据库已更新，需要重新提取特征")
                return None, None
            
            # 缓存有效
            features_db = cache_data.get('features_db', {})
            metadata = cache_data.get('metadata', {})
            
            print(f"[缓存] ✅ 成功加载缓存")
            print(f"  - 缓存时间: {metadata.get('timestamp', 'Unknown')}")
            print(f"  - 英雄数量: {len(features_db)}")
            
            return features_db, metadata
            
        except Exception as e:
            print(f"[缓存] 加载失败: {e}")
            return None, None
    
    def save(self, features_db, metadata=None):
        """
        保存缓存
        
        Args:
            features_db: 特征向量字典 {name: vector}
            metadata: 额外的元数据
        """
        try:
            cache_data = {
                'version': self.cache_version,
                'db_hash': self._get_db_hash(),
                'features_db': features_db,
                'metadata': metadata or {},
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            
            with open(self.cache_file, 'wb') as f:
                pickle.dump(cache_data, f)
            
            print(f"[缓存] ✅ 缓存已保存")
            print(f"  - 路径: {self.cache_file}")
            print(f"  - 大小: {os.path.getsize(self.cache_file) / 1024:.1f} KB")
            
        except Exception as e:
            print(f"[缓存] 保存失败: {e}")
    
    def clear(self):
        """清除缓存"""
        if os.path.exists(self.cache_file):
            os.remove(self.cache_file)
            print("[缓存] 缓存已清除")
        else:
            print("[缓存] 缓存文件不存在")
    
    def info(self):
        """显示缓存信息"""
        if not os.path.exists(self.cache_file):
            print("[缓存] 缓存文件不存在")
            return
        
        try:
            with open(self.cache_file, 'rb') as f:
                cache_data = pickle.load(f)
            
            print("\n========== 缓存信息 ==========")
            print(f"版本: {cache_data.get('version', 'Unknown')}")
            print(f"时间: {cache_data.get('timestamp', 'Unknown')}")
            print(f"数据库哈希: {cache_data.get('db_hash', 'Unknown')}")
            print(f"英雄数量: {len(cache_data.get('features_db', {}))}")
            print(f"文件大小: {os.path.getsize(self.cache_file) / 1024:.1f} KB")
            
            metadata = cache_data.get('metadata', {})
            if metadata:
                print(f"\n元数据:")
                for key, value in metadata.items():
                    print(f"  {key}: {value}")
            
            print("============================\n")
            
        except Exception as e:
            print(f"[缓存] 读取信息失败: {e}")
