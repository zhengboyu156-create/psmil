from __future__ import print_function, division
import os
import torch
import numpy as np
import pandas as pd
import math
import re
import pdb
import pickle
import warnings
from torch.utils.data import Dataset
import h5py

from utils.utils import generate_split, nth

def slide_id_to_pt_stem(slide_id):
	"""Remove a literal ``.tif`` suffix only.

	``str.rstrip('.tif')`` strips any trailing characters in the set ``{., t, i, f}``,
	which corrupts TCGA slide IDs whose UUID ends in ``f`` (e.g. ``...fe16f`` → ``...fe16``).
	"""
	s = str(slide_id)
	return s[:-4] if len(s) > 4 and s.lower().endswith('.tif') else s


def resolve_pt_path(pt_files_dir, stem):
	"""Resolve ``{stem}.pt`` under pt_files_dir; try exact basename then case-insensitive (TCGA UUID 大小写).
	   如果直接在 pt_files_dir 下找不到，也在 pt_files_dir 的直接子目录中递归查找。
	"""
	name = stem + '.pt'
	p = os.path.join(pt_files_dir, name)
	if os.path.isfile(p):
		return p
	want = name.lower()
	if not os.path.isdir(pt_files_dir):
		raise FileNotFoundError('pt_files 目录不存在: %s （查找 %s）' % (pt_files_dir, name))
	# 先在当前目录做大小写不敏感查找
	for fn in os.listdir(pt_files_dir):
		if fn.lower() == want:
			return os.path.join(pt_files_dir, fn)
	# 如果在直接子目录中找（BRACS 结构：bracs-conch/pt_files_5x/xxx.pt）
	for subdir in os.listdir(pt_files_dir):
		sub_path = os.path.join(pt_files_dir, subdir)
		if os.path.isdir(sub_path):
			for fn in os.listdir(sub_path):
				if fn.lower() == want:
					return os.path.join(sub_path, fn)
	raise FileNotFoundError('未找到特征文件: %s / %s （已做大小写不敏感匹配）' % (pt_files_dir, name))


def _torch_load_compat(path, map_location=None):
	"""PyTorch 2.6+ 默认 weights_only=True，旧数据文件可能包含 numpy 对象导致加载失败。
	这里显式降级为 weights_only=False（仅用于本地数据文件）。
	"""
	try:
		return torch.load(path, map_location=map_location, weights_only=False)
	except TypeError:
		# older torch without weights_only
		return torch.load(path, map_location=map_location)


def save_splits(split_datasets, column_keys, filename, boolean_style=False):
	splits = [split_datasets[i].slide_data['slide_id'] for i in range(len(split_datasets))]
	if not boolean_style:
		df = pd.concat(splits, ignore_index=True, axis=1)
		df.columns = column_keys
	else:
		df = pd.concat(splits, ignore_index = True, axis=0)
		index = df.values.tolist()
		one_hot = np.eye(len(split_datasets)).astype(bool)
		bool_array = np.repeat(one_hot, [len(dset) for dset in split_datasets], axis=0)
		df = pd.DataFrame(bool_array, index=index, columns = ['train', 'val', 'test'])

	df.to_csv(filename)
	print()

class Generic_WSI_Classification_Dataset(Dataset):
	def __init__(self,
				 csv_path = 'dataset_csv/ccrcc_clean.csv',
				 mode = 'clam',
				 shuffle = False,
				 seed = 7,
				 print_info = True,
				 label_dict = {},
				 filter_dict = {},
				 ignore=[],
				 patient_strat=False,
				 label_col = None,
				 patient_voting = 'max',
				 multi_zoom_map_path = None,
				 use_zoom_level = 'medium',
				 ):
		"""
		Args:
			csv_file (string): Path to the csv file with annotations.
			shuffle (boolean): Whether to shuffle
			seed (int): random seed for shuffling the data
			print_info (boolean): Whether to print a summary of the dataset
			label_dict (dict): Dictionary with key, value pairs for converting str labels to int
			ignore (list): List containing class labels to ignore
		"""
		self.label_dict = label_dict
		self.num_classes = len(set(self.label_dict.values()))
		self.seed = seed
		self.print_info = print_info
		self.patient_strat = patient_strat
		self.train_ids, self.val_ids, self.test_ids  = (None, None, None)
		self.data_dir_s = None
		self.multi_zoom_map_path = multi_zoom_map_path
		self.use_zoom_level = use_zoom_level
		self.data_dir_l = None
		if not label_col:
			label_col = 'label'
		self.label_col = label_col

		slide_data = pd.read_csv(csv_path, dtype=str)
		slide_data = self.filter_df(slide_data, filter_dict)
		slide_data = self.df_prep(slide_data, self.label_dict, ignore, self.label_col)

		###shuffle data
		if shuffle:
			np.random.seed(seed)
			np.random.shuffle(slide_data)

		self.slide_data = slide_data

		self.patient_data_prep(patient_voting)  # 获得每个病人的数据
		self.mode = mode
		self.cls_ids_prep()

		if print_info:
			self.summarize()

	def cls_ids_prep(self):
		# store ids corresponding each class at the patient or case level
		self.patient_cls_ids = [[] for i in range(self.num_classes)]
		for i in range(self.num_classes):
			self.patient_cls_ids[i] = np.where(self.patient_data['label'] == i)[0]

		# store ids corresponding each class at the slide level
		self.slide_cls_ids = [[] for i in range(self.num_classes)]
		for i in range(self.num_classes):
			self.slide_cls_ids[i] = np.where(self.slide_data['label'] == i)[0]

	def patient_data_prep(self, patient_voting='max'):
		patients = np.unique(np.array(self.slide_data['case_id'])) # get unique patients
		patient_labels = []

		for p in patients:
			locations = self.slide_data[self.slide_data['case_id'] == p].index.tolist()
			assert len(locations) > 0
			label = self.slide_data['label'][locations].values
			if patient_voting == 'max':
				label = label.max() # get patient label (MIL convention)
			elif patient_voting == 'maj':
				label = np.asarray(label).astype(int)
				vals, counts = np.unique(label, return_counts=True)
				label = vals[np.argmax(counts)]
			else:
				raise NotImplementedError
			patient_labels.append(label)

		self.patient_data = {'case_id':patients, 'label':np.array(patient_labels)}

	@staticmethod
	def df_prep(data, label_dict, ignore, label_col):
		if label_col != 'label':
			data['label'] = data[label_col].copy()

		mask = data['label'].isin(ignore)
		data = data[~mask]
		data.reset_index(drop=True, inplace=True)
		for i in data.index:
			key = data.loc[i, 'label']
			data.at[i, 'label'] = label_dict[key]

		return data

	def filter_df(self, df, filter_dict={}):
		if len(filter_dict) > 0:
			filter_mask = np.full(len(df), True, bool)
			# assert 'label' not in filter_dict.keys()
			for key, val in filter_dict.items():
				mask = df[key].isin(val)
				filter_mask = np.logical_and(filter_mask, mask)
			df = df[filter_mask]
		return df

	def __len__(self):
		if self.patient_strat:
			return len(self.patient_data['case_id'])

		else:
			return len(self.slide_data)

	def summarize(self):
		print("label column: {}".format(self.label_col))
		print("label dictionary: {}".format(self.label_dict))
		print("number of classes: {}".format(self.num_classes))
		print("slide-level counts: ", '\n', self.slide_data['label'].value_counts(sort = False))
		for i in range(self.num_classes):
			print('Patient-LVL; Number of samples registered in class %d: %d' % (i, self.patient_cls_ids[i].shape[0]))
			print('Slide-LVL; Number of samples registered in class %d: %d' % (i, self.slide_cls_ids[i].shape[0]))

	def create_splits(self, k = 3, val_num = (25, 25), test_num = (40, 40), label_frac = 1.0, custom_test_ids = None):
		settings = {
			'n_splits' : k,
			'val_num' : val_num,
			'test_num': test_num,
			'label_frac': label_frac,
			'seed': self.seed,
			'custom_test_ids': custom_test_ids
		}

		if self.patient_strat:
			settings.update({'cls_ids' : self.patient_cls_ids, 'samples': len(self.patient_data['case_id'])})
		else:
			settings.update({'cls_ids' : self.slide_cls_ids, 'samples': len(self.slide_data)})

		self.split_gen = generate_split(**settings)

	def set_splits(self,start_from=None):
		if start_from:
			ids = nth(self.split_gen, start_from)

		else:
			ids = next(self.split_gen)

		if self.patient_strat:
			slide_ids = [[] for i in range(len(ids))]

			for split in range(len(ids)):
				for idx in ids[split]:
					case_id = self.patient_data['case_id'][idx]
					slide_indices = self.slide_data[self.slide_data['case_id'] == case_id].index.tolist()
					slide_ids[split].extend(slide_indices)

			self.train_ids, self.val_ids, self.test_ids = slide_ids[0], slide_ids[1], slide_ids[2]

		else:
			self.train_ids, self.val_ids, self.test_ids = ids

	def get_split_from_df(self, all_splits, split_key='train'):
		split = all_splits[split_key]
		split = split.dropna().reset_index(drop=True)

		if len(split) > 0:
			mask = self.slide_data['slide_id'].isin(split.tolist())
			df_slice = self.slide_data[mask].reset_index(drop=True)
			split = Generic_Split(df_slice, data_dir_s=self.data_dir_s, data_dir_l=self.data_dir_l, data_dir_xl=getattr(self, 'data_dir_xl', None), mode=self.mode, num_classes=self.num_classes, multi_zoom_map_path=self.multi_zoom_map_path, use_zoom_level=self.use_zoom_level)
		else:
			split = None

		return split

	def get_merged_split_from_df(self, all_splits, split_keys=['train']):
		merged_split = []
		for split_key in split_keys:
			split = all_splits[split_key]
			split = split.dropna().reset_index(drop=True).tolist()
			merged_split.extend(split)

		if len(split) > 0:
			mask = self.slide_data['slide_id'].isin(merged_split)
			df_slice = self.slide_data[mask].reset_index(drop=True)
			split = Generic_Split(df_slice, data_dir_s=self.data_dir_s, data_dir_l=self.data_dir_l, data_dir_xl=getattr(self, 'data_dir_xl', None), mode=self.mode, num_classes=self.num_classes, multi_zoom_map_path=self.multi_zoom_map_path, use_zoom_level=self.use_zoom_level)
		else:
			split = None

		return split


	def return_splits(self, from_id=True, csv_path=None):

		if from_id:
			if len(self.train_ids) > 0:
				train_data = self.slide_data.loc[self.train_ids].reset_index(drop=True)
				train_split = Generic_Split(train_data, data_dir_s=self.data_dir_s, data_dir_l=self.data_dir_l, data_dir_xl=getattr(self, 'data_dir_xl', None), mode=self.mode,  num_classes=self.num_classes, multi_zoom_map_path=self.multi_zoom_map_path, use_zoom_level=self.use_zoom_level)

			else:
				train_split = None

			if len(self.val_ids) > 0:
				val_data = self.slide_data.loc[self.val_ids].reset_index(drop=True)
				val_split = Generic_Split(val_data, data_dir_s=self.data_dir_s, data_dir_l=self.data_dir_l, data_dir_xl=getattr(self, 'data_dir_xl', None), mode=self.mode,  num_classes=self.num_classes, multi_zoom_map_path=self.multi_zoom_map_path, use_zoom_level=self.use_zoom_level)

			else:
				val_split = None

			if len(self.test_ids) > 0:
				test_data = self.slide_data.loc[self.test_ids].reset_index(drop=True)
				test_split = Generic_Split(test_data, data_dir_s=self.data_dir_s, data_dir_l=self.data_dir_l, data_dir_xl=getattr(self, 'data_dir_xl', None), mode=self.mode, num_classes=self.num_classes, multi_zoom_map_path=self.multi_zoom_map_path, use_zoom_level=self.use_zoom_level)

			else:
				test_split = None


		else:
			assert csv_path
			all_splits = pd.read_csv(csv_path, dtype=self.slide_data['slide_id'].dtype)  # Without "dtype=self.slide_data['slide_id'].dtype", read_csv() will convert all-number columns to a numerical type. Even if we convert numerical columns back to objects later, we may lose zero-padding in the process; the columns must be correctly read in from the get-go. When we compare the individual train/val/test columns to self.slide_data['slide_id'] in the get_split_from_df() method, we cannot compare objects (strings) to numbers or even to incorrectly zero-padded objects/strings. An example of this breaking is shown in https://github.com/andrew-weisman/clam_analysis/tree/main/datatype_comparison_bug-2021-12-01.
			train_split = self.get_split_from_df(all_splits, 'train')  # feature, label
			val_split = self.get_split_from_df(all_splits, 'val')
			test_split = self.get_split_from_df(all_splits, 'test')

		return train_split, val_split, test_split

	def get_list(self, ids):
		return self.slide_data['slide_id'][ids]

	def getlabel(self, ids):
		return self.slide_data['label'][ids]

	def __getitem__(self, idx):
		return None

	def test_split_gen(self, return_descriptor=False):

		if return_descriptor:
			index = [list(self.label_dict.keys())[list(self.label_dict.values()).index(i)] for i in range(self.num_classes)]
			columns = ['train', 'val', 'test']
			df = pd.DataFrame(np.full((len(index), len(columns)), 0, dtype=np.int32), index= index,
							  columns= columns)

		count = len(self.train_ids)
		print('\nnumber of training samples: {}'.format(count))
		labels = self.getlabel(self.train_ids)
		unique, counts = np.unique(labels, return_counts=True)
		for u in range(len(unique)):
			print('number of samples in cls {}: {}'.format(unique[u], counts[u]))
			if return_descriptor:
				df.loc[index[u], 'train'] = counts[u]

		count = len(self.val_ids)
		print('\nnumber of val samples: {}'.format(count))
		labels = self.getlabel(self.val_ids)
		unique, counts = np.unique(labels, return_counts=True)
		for u in range(len(unique)):
			print('number of samples in cls {}: {}'.format(unique[u], counts[u]))
			if return_descriptor:
				df.loc[index[u], 'val'] = counts[u]

		count = len(self.test_ids)
		print('\nnumber of test samples: {}'.format(count))
		labels = self.getlabel(self.test_ids)
		unique, counts = np.unique(labels, return_counts=True)
		for u in range(len(unique)):
			print('number of samples in cls {}: {}'.format(unique[u], counts[u]))
			if return_descriptor:
				df.loc[index[u], 'test'] = counts[u]

		assert len(np.intersect1d(self.train_ids, self.test_ids)) == 0
		assert len(np.intersect1d(self.train_ids, self.val_ids)) == 0
		# assert len(np.intersect1d(self.val_ids, self.test_ids)) == 0

		if return_descriptor:
			return df

	def save_split(self, filename):
		train_split = self.get_list(self.train_ids)
		val_split = self.get_list(self.val_ids)
		test_split = self.get_list(self.test_ids)
		df_tr = pd.DataFrame({'train': train_split})
		df_v = pd.DataFrame({'val': val_split})
		df_t = pd.DataFrame({'test': test_split})
		df = pd.concat([df_tr, df_v, df_t], axis=1)
		df.to_csv(filename, index = False)

class Generic_MIL_Dataset(Generic_WSI_Classification_Dataset):
	def __init__(self,
				 data_dir_s,
				 data_dir_l,
				 mode,
				 multi_zoom_map_path=None,
				 **kwargs):

		super(Generic_MIL_Dataset, self).__init__(**kwargs)
		self.data_dir_s = data_dir_s
		self.data_dir_l = data_dir_l
		self.mode = mode
		self.multi_zoom_map_path = multi_zoom_map_path
		self.use_h5 = False

	def load_from_h5(self, toggle):
		self.use_h5 = toggle

	def __getitem__(self, idx):
		slide_id = self.slide_data['slide_id'][idx]
		label = self.slide_data['label'][idx]
		if type(self.data_dir_s) == dict and type(self.data_dir_l) == dict:
			source = self.slide_data['source'][idx]
			data_dir_s = self.data_dir_s['source']
			data_dir_l = self.data_dir_l['source']
		else:
			data_dir_s = self.data_dir_s
			data_dir_l = self.data_dir_l

		if not self.use_h5:
			if self.data_dir_s and self.data_dir_l:
				if(self.mode == 'clam'):
					full_path = resolve_pt_path(os.path.join(data_dir_s, 'pt_files'), slide_id_to_pt_stem(slide_id))
					features = _torch_load_compat(full_path)
					return features, label
				if(self.mode == 'transformer'):
					stem_s = slide_id_to_pt_stem(slide_id)
					pt_sub_s = os.path.join(data_dir_s, 'pt_files', stem_s)
					pt_direct_s = os.path.join(data_dir_s, stem_s)
					full_path_s = pt_sub_s if os.path.isdir(pt_sub_s) or os.path.isfile(pt_sub_s + '.pt') else pt_direct_s
					features_s = _torch_load_compat(resolve_pt_path(os.path.join(data_dir_s, 'pt_files'), stem_s) if os.path.isdir(os.path.join(data_dir_s, 'pt_files')) else full_path_s)

					stem_l = slide_id_to_pt_stem(slide_id)
					pt_sub_l = os.path.join(data_dir_l, 'pt_files', stem_l)
					pt_direct_l = os.path.join(data_dir_l, stem_l)
					full_path_l = pt_sub_l if os.path.isdir(pt_sub_l) or os.path.isfile(pt_sub_l + '.pt') else pt_direct_l
					features_l = _torch_load_compat(resolve_pt_path(os.path.join(data_dir_l, 'pt_files'), stem_l) if os.path.isdir(os.path.join(data_dir_l, 'pt_files')) else full_path_l)

					patch_label = torch.zeros((features_s.shape[0]))
					# attn_path = os.path.join(data_dir_s, 'patch_label', '{}.pt'.format(slide_id))
					# if(os.path.exists(attn_path)):
					# 	patch_label = torch.load(attn_path)
					# attn_mask = features_l

					# 低分辨率patch的坐标信息
					# coord_path_s = os.path.join(data_dir_s, 'h5_files', '{}.h5'.format(slide_id))
					# import h5py
					# print(coord_path_s)
					# coords_s = torch.from_numpy(np.array(h5py.File(coord_path_s, 'r')['coords']))

					# 高分辨率patch的坐标信息
					# coord_path_l = os.path.join(data_dir_l, 'h5_files', '{}.h5'.format(slide_id))
					# coords_l = torch.from_numpy(np.array(h5py.File(coord_path_l, 'r')['coords']))


					slide_name_tensor = torch.tensor([ord(char) for char in str(slide_id)], dtype=torch.int)

					return features_s, features_s, features_l, features_l, label, patch_label, slide_name_tensor

				if(self.mode == 'graph'):
					full_path_s = os.path.join(data_dir_s, 'graph_files', '{}.pt'.format(slide_id))
					features_s = torch.load(full_path_s)
					full_path_l = os.path.join(data_dir_l, 'graph_files', '{}.pt'.format(slide_id))
					features_l = torch.load(full_path_l)

					# attn_path = os.path.join(data_dir_l, 'attn_mask', '{}.pt'.format(slide_id.rstrip('.svs')))
					# attn_mask = torch.load(attn_path)
					attn_mask = features_l

					# 低分辨率patch的坐标信息
					coord_path_s = os.path.join(data_dir_s, 'h5_files', '{}.h5'.format(slide_id))
					import h5py
					coords_s = torch.from_numpy(np.array(h5py.File(coord_path_s, 'r')['coords']))

					# 高分辨率patch的坐标信息
					coord_path_l = os.path.join(data_dir_l, 'h5_files', '{}.h5'.format(slide_id))
					coords_l = torch.from_numpy(np.array(h5py.File(coord_path_l, 'r')['coords']))


					return features_s, coords_s, features_l, coords_l, label

			else:
				return slide_id, label

		else:
			full_path = os.path.join(data_dir_s, 'h5_files', '{}.h5'.format(slide_id))
			with h5py.File(full_path,'r') as hdf5_file:
				features = hdf5_file['features'][:]
				coords = hdf5_file['coords'][:]

			features = torch.from_numpy(features)
			return features, label, coords


class Generic_Split(Generic_MIL_Dataset):
	def __init__(self, slide_data, data_dir_s=None, data_dir_l=None, data_dir_xl=None, mode='clam', num_classes=2, multi_zoom_map_path=None, use_zoom_level='medium'):
		self.use_h5 = False
		self.slide_data = slide_data
		self.data_dir_s = data_dir_s      # 10x
		self.data_dir_l = data_dir_l      # 20x
		self.data_dir_xl = data_dir_xl    # 40x (新增)
		self.mode = mode
		self.use_zoom_level = use_zoom_level
		self.num_classes = num_classes
		self.slide_cls_ids = [[] for i in range(self.num_classes)]
		for i in range(self.num_classes):
			self.slide_cls_ids[i] = np.where(self.slide_data['label'] == i)[0]

		# 阶段1：加载multi_zoom_map
		self.multi_zoom_map = None
		if multi_zoom_map_path is not None and os.path.exists(multi_zoom_map_path):
			import pickle
			with open(multi_zoom_map_path, 'rb') as f:
				self.multi_zoom_map = pickle.load(f)

	def __len__(self):
		return len(self.slide_data)

	def _load_h5_coords(self, h5_path):
		"""从.h5文件读取坐标"""
		try:
			with h5py.File(h5_path, 'r') as f:
				coords = f['coords'][:]
			return torch.from_numpy(coords).float()
		except Exception as e:
			return None

	def __getitem__(self, idx):
		"""支持三倍率的数据加载"""
		slide_id = self.slide_data['slide_id'][idx]
		label = self.slide_data['label'][idx]

		if type(self.data_dir_s) == dict and type(self.data_dir_l) == dict:
			source = self.slide_data['source'][idx]
			data_dir_s = self.data_dir_s[source]
			data_dir_l = self.data_dir_l[source]
			data_dir_xl = self.data_dir_xl[source] if self.data_dir_xl and isinstance(self.data_dir_xl, dict) else self.data_dir_xl
		else:
			data_dir_s = self.data_dir_s
			data_dir_l = self.data_dir_l
			data_dir_xl = self.data_dir_xl

		stem = slide_id_to_pt_stem(slide_id)
		pt_dir_s = os.path.join(data_dir_s, 'pt_files') if data_dir_s else None
		pt_dir_l = os.path.join(data_dir_l, 'pt_files') if data_dir_l else None
		pt_dir_xl = os.path.join(data_dir_xl, 'pt_files') if data_dir_xl else None
		uz = getattr(self, 'use_zoom_level', 'medium')

		data_s = data_l = data_xl = None
		coords_s = coords_l = coords_xl = None

		def _load_branch(load_s_branch=False, load_l_branch=False, load_xl_branch=False):
			nonlocal data_s, data_l, data_xl, coords_s, coords_l, coords_xl
			if load_s_branch and pt_dir_s:
				path = resolve_pt_path(pt_dir_s, stem)
				data_s = _torch_load_compat(path)
				h5p = os.path.join(data_dir_s, 'h5_files', '{}.h5'.format(stem))
				coords_s = self._load_h5_coords(h5p)
			if load_l_branch and pt_dir_l:
				path = resolve_pt_path(pt_dir_l, stem)
				data_l = _torch_load_compat(path)
				h5p = os.path.join(data_dir_l, 'h5_files', '{}.h5'.format(stem))
				coords_l = self._load_h5_coords(h5p)
			if load_xl_branch and pt_dir_xl:
				path = resolve_pt_path(pt_dir_xl, stem)
				data_xl = _torch_load_compat(path)
				h5p = os.path.join(data_dir_xl, 'h5_files', '{}.h5'.format(stem))
				coords_xl = self._load_h5_coords(h5p)

		# 根据use_zoom_level加载不同倍率的特征
		if uz == 'small':
			_load_branch(load_s_branch=True)
			data_l = data_s
			coords_l = coords_s
		elif uz == 'large':
			_load_branch(load_l_branch=True)
			data_s = data_l
			coords_s = coords_l
		elif uz == 'xlarge':
			_load_branch(load_xl_branch=True)
			data_s = data_xl
			coords_s = coords_xl
		elif uz == 'all':
			# 加载所有三个倍率
			_load_branch(load_s_branch=True, load_l_branch=True, load_xl_branch=True)
		else:  # 'medium' 或其他默认值
			_load_branch(load_s_branch=True, load_l_branch=True)

		# 获取zoom_map
		zoom_map = None
		if self.multi_zoom_map is not None and slide_id in self.multi_zoom_map:
			zoom_map = self.multi_zoom_map[slide_id]

		# CoT / transformer：collate_tranformer 需要 7 元组，与 Generic_MIL_Dataset 一致
		if self.mode == 'transformer':
			lb = int(label)
			if not isinstance(data_s, torch.Tensor):
				data_s = torch.as_tensor(data_s)
			if not isinstance(data_l, torch.Tensor):
				data_l = torch.as_tensor(data_l)
			data_s = data_s.float()
			data_l = data_l.float()
			cs = coords_s if coords_s is not None else data_s
			cl = coords_l if coords_l is not None else data_l
			if not isinstance(cs, torch.Tensor):
				cs = torch.as_tensor(cs)
			if not isinstance(cl, torch.Tensor):
				cl = torch.as_tensor(cl)
			cs = cs.float()
			cl = cl.float()
			patch_label = torch.zeros((data_s.shape[0]), dtype=torch.float32)
			slide_name_tensor = torch.tensor([ord(c) for c in str(slide_id)], dtype=torch.int)
			return (data_s, cs, data_l, cl, lb, patch_label, slide_name_tensor)

		# 返回新的数据格式（支持三倍率）
		return {
			'data_s': data_s,      # 10x
			'coords_s': coords_s,
			'data_l': data_l,      # 20x
			'coords_l': coords_l,
			'data_xl': data_xl,    # 40x (新增)
			'coords_xl': coords_xl,
			'zoom_map': zoom_map,
			'label': int(label),
			'slide_id': slide_id
		}
class MultiResolutionDataset(Dataset):
    """多倍率 .pt bags + multi_zoom_map；5_10_20 时物理 5/10/20x 与模型槽位 x_5x/x_10x/x_20x（粗/中/细）对应。"""
    _warned_missing_fine_map = False

    def __init__(self,
                 csv_path=None,
                 data_dirs=None, # 5_10_20: {'5x','10x','20x'}; 10_20_40: {'10x','20x','40x'}
                 map_dir=None,
                 label_dict={'LUAD': 0, 'LUSC': 1},
                 label_col='label',
                 multires_preset='10_20_40',
                 preload=True,
                 _slide_data=None,
                 _preloaded_features=None,
                 _preloaded_maps=None,
                 _preloaded_s_cands=None):
        if _slide_data is not None:
            self.slide_data = _slide_data.reset_index(drop=True)
        else:
            self.slide_data = pd.read_csv(csv_path)
        self.data_dirs = data_dirs
        self.map_dir = map_dir
        self.label_dict = label_dict
        self.label_col = label_col
        self.multires_preset = multires_preset

        # 预加载 slide_ids
        self.slide_ids = self.slide_data['slide_id'].tolist()
        self.labels = [self.label_dict[l] for l in self.slide_data[self.label_col].tolist()]

        # 构建 slide_cls_ids（支持 weighted_sample）
        n_classes = len(self.label_dict)
        self.slide_cls_ids = {c: [] for c in range(n_classes)}
        for idx, label in enumerate(self.labels):
            self.slide_cls_ids[label].append(idx)

        # 预加载：一次性读所有 .pt 到内存，避免每个 batch 都读磁盘
        self._preloaded_features = _preloaded_features
        self._preloaded_maps = _preloaded_maps
        self._preloaded_s_cands = _preloaded_s_cands
        if preload and _preloaded_features is None and data_dirs is not None and map_dir is not None:
            print(f'[Preload] Loading all BRACS features & maps into RAM...', flush=True)
            self._preloaded_features = {}  # slide_id -> {res: tensor}
            self._preloaded_maps = {}      # slide_id -> mappings dict
            self._preloaded_s_cands = {}   # slide_id -> tensor or None
            self._do_preload()
            print(f'[Preload] Done. {len(self._preloaded_features)} slides cached.', flush=True)

    def _do_preload(self):
        """一次性加载所有 slide 的 feature + map 到内存"""
        import tqdm
        res_keys = ('5x', '10x', '20x') if self.multires_preset == '5_10_20' else ('10x', '20x', '40x')
        for slide_id in tqdm.tqdm(self.slide_ids, desc='[Preload]'):
            # 加载三个倍率特征
            feats = {}
            for res in res_keys:
                try:
                    pt_path = os.path.join(self.data_dirs[res], f"{slide_id}.pt")
                    if not os.path.exists(pt_path):
                        pt_path = os.path.join(self.data_dirs[res], f"pt_files_{res}", f"{slide_id}.pt")
                        if not os.path.exists(pt_path):
                            pt_path = os.path.join(self.data_dirs[res], 'pt_files', f"{slide_id}.pt")
                            if not os.path.exists(pt_path):
                                pt_path = resolve_pt_path(self.data_dirs[res], slide_id)
                    feats[res] = _torch_load_compat(pt_path)
                except (FileNotFoundError, OSError):
                    feats[res] = torch.empty(0, 512)

            # 加载 map
            map_info_path = os.path.join(self.map_dir, 'multi_zoom_map', f"{slide_id}_map_info.pt")
            if not os.path.exists(map_info_path):
                map_info_path = os.path.join(self.map_dir, f"{slide_id}_map_info.pt")
            try:
                map_info = _torch_load_compat(map_info_path)
                maps = map_info.get('mappings_high2low', {})
            except FileNotFoundError:
                maps = {}

            self._preloaded_features[slide_id] = feats
            self._preloaded_maps[slide_id] = maps

            # 尝试加载 s_cand
            s_cand = None
            for res in res_keys:
                base = os.path.dirname(self.data_dirs[res].rstrip('/\\'))
                cand_path = os.path.join(base, 'e6_filters', f'{slide_id}_s_cand.pt')
                if not os.path.exists(cand_path):
                    cand_path = os.path.join(self.data_dirs[res], 'e6_filters', f'{slide_id}_s_cand.pt')
                if os.path.exists(cand_path):
                    s_cand = _torch_load_compat(cand_path)
                    break
            self._preloaded_s_cands[slide_id] = s_cand

    def return_splits(self, from_id=True, csv_path=None):
        assert not from_id and csv_path, "MultiResolutionDataset.return_splits requires from_id=False and csv_path"
        all_splits = pd.read_csv(csv_path, dtype=str)

        # 检测格式：bracs_splits_5fold 用 split_role 列 (5-fold CV)
        # 兼容旧格式：train / val / test 三列 (每列是 slide_id 列表)
        split_col = None
        if 'split_role' in all_splits.columns:
            split_col = 'split_role'
        elif 'split' in all_splits.columns:
            split_col = 'split'

        def _make_subset_from_col(split_val):
            """从 split 列值 (train/val/test) 筛选"""
            ids = all_splits[all_splits[split_col] == split_val]['slide_id'].dropna().tolist()
            ids = [s for s in ids if s.strip()]
            sub = self.slide_data[self.slide_data['slide_id'].isin(ids)]
            if len(sub) == 0:
                return None
            return MultiResolutionDataset(_slide_data=sub, data_dirs=self.data_dirs,
                                          map_dir=self.map_dir, label_dict=self.label_dict,
                                          label_col=self.label_col,
                                          multires_preset=self.multires_preset,
                                          preload=False,
                                          _preloaded_features=self._preloaded_features,
                                          _preloaded_maps=self._preloaded_maps,
                                          _preloaded_s_cands=self._preloaded_s_cands)

        def _make_subset_from_cols(col):
            """从 train/val/test 列 (每列是 slide_id 列表) 筛选"""
            ids = all_splits[col].dropna().tolist()
            ids = [s for s in ids if s.strip()]
            sub = self.slide_data[self.slide_data['slide_id'].isin(ids)]
            if len(sub) == 0:
                return None
            return MultiResolutionDataset(_slide_data=sub, data_dirs=self.data_dirs,
                                          map_dir=self.map_dir, label_dict=self.label_dict,
                                          label_col=self.label_col,
                                          multires_preset=self.multires_preset,
                                          preload=False,
                                          _preloaded_features=self._preloaded_features,
                                          _preloaded_maps=self._preloaded_maps,
                                          _preloaded_s_cands=self._preloaded_s_cands)

        if split_col is not None:
            return (_make_subset_from_col('train'),
                    _make_subset_from_col('val'),
                    _make_subset_from_col('test'))
        else:
            return (_make_subset_from_cols('train'),
                    _make_subset_from_cols('val'),
                    _make_subset_from_cols('test'))

    def __len__(self):
        return len(self.slide_ids)

    def getlabel(self, idx):
        return self.labels[idx]

    def __getitem__(self, idx):
        slide_id = self.slide_ids[idx]
        label = self.labels[idx]

        if self.multires_preset == '5_10_20':
            res_keys = ('5x', '10x', '20x')
            map_k1, map_k2 = '5x_to_10x_high2low', '10x_to_20x_high2low'  # FIX
        else:
            res_keys = ('10x', '20x', '40x')
            map_k1, map_k2 = '10x_to_20x', '20x_to_40x'

        # Fast path: 使用预加载数据（已经在 __init__ 时读入内存）
        if self._preloaded_features is not None and slide_id in self._preloaded_features:
            features = self._preloaded_features[slide_id]
            mappings = self._preloaded_maps.get(slide_id, {})
            s_cand = self._preloaded_s_cands.get(slide_id, None)

            features = {res: features.get(res, torch.empty(0, 512)) for res in res_keys}

            def _get_map_cached(k: str, legacy_k: str):
                if k in mappings:
                    return mappings[k], k
                if legacy_k in mappings:
                    return mappings[legacy_k], legacy_k
                return None, None

            m1, _ = _get_map_cached(map_k1, '5x_to_10x')
            if m1 is None:
                n_low = features[res_keys[0]].shape[0]
                m1 = torch.full((n_low, 1), -1, dtype=torch.long)
            mapping_5x_10x = m1

            m2, _ = _get_map_cached(map_k2, '10x_to_20x')
            if m2 is None:
                n_mid = features[res_keys[1]].shape[0]
                w = mapping_5x_10x.shape[1] if mapping_5x_10x.dim() > 1 else 1
                m2 = torch.full((n_mid, w), -1, dtype=mapping_5x_10x.dtype)
            mapping_10x_20x = m2

            return {
                'x_5x': features[res_keys[0]],
                'x_10x': features[res_keys[1]],
                'x_20x': features[res_keys[2]],
                'map_5_10': mapping_5x_10x,
                'map_10_20': mapping_10x_20x,
                'label': label,
                'slide_id': slide_id,
                's_cand_6': s_cand,
            }

        # Slow path: 从磁盘读取（preload=False 时的回退）
        features = {}
        for res in res_keys:
            try:
                pt_path = os.path.join(self.data_dirs[res], f"{slide_id}.pt")
                if not os.path.exists(pt_path):
                    pt_path = os.path.join(self.data_dirs[res], f"pt_files_{res}", f"{slide_id}.pt")
                    if not os.path.exists(pt_path):
                        pt_path = os.path.join(self.data_dirs[res], 'pt_files', f"{slide_id}.pt")
                        if not os.path.exists(pt_path):
                            pt_path = resolve_pt_path(self.data_dirs[res], slide_id)
                features[res] = _torch_load_compat(pt_path)
            except FileNotFoundError:
                features[res] = torch.empty(0, 512)

        try:
            map_info_path = os.path.join(self.map_dir, 'multi_zoom_map', f"{slide_id}_map_info.pt")
            if not os.path.exists(map_info_path):
                map_info_path = os.path.join(self.map_dir, f"{slide_id}_map_info.pt")
                if not os.path.exists(map_info_path):
                    raise FileNotFoundError(f"Mapping info not found for {slide_id}")
            map_info = _torch_load_compat(map_info_path)
        except FileNotFoundError:
            map_info = {'mappings_high2low': {}}
        mappings = map_info['mappings_high2low']  # FIX: high2low (parent index)

        def _get_map(k: str, legacy_k: str):
            if k in mappings:
                return mappings[k], k
            if legacy_k in mappings:
                return mappings[legacy_k], legacy_k
            return None, None

        m1, used_k1 = _get_map(map_k1, '5x_to_10x')
        if m1 is None:
            n_low = features[res_keys[0]].shape[0]
            m1 = torch.full((n_low, 1), -1, dtype=torch.long)
            used_k1 = '(missing→all -1)'
        mapping_5x_10x = m1

        m2, used_k2 = _get_map(map_k2, '10x_to_20x')
        if m2 is None:
            n_mid = features[res_keys[1]].shape[0]
            w = mapping_5x_10x.shape[1] if getattr(mapping_5x_10x, 'dim', lambda: 1)() > 1 else 1
            m2 = torch.full((n_mid, w), -1, dtype=mapping_5x_10x.dtype)
            used_k2 = '(missing→all -1)'
        mapping_10x_20x = m2

        s_cand = None
        for res in res_keys:
            base = os.path.dirname(self.data_dirs[res].rstrip('/\\'))
            cand_path = os.path.join(base, 'e6_filters', f'{slide_id}_s_cand.pt')
            if not os.path.exists(cand_path):
                cand_path = os.path.join(self.data_dirs[res], 'e6_filters', f'{slide_id}_s_cand.pt')
            if os.path.exists(cand_path):
                s_cand = _torch_load_compat(cand_path)
                break

        return {
            'x_5x': features[res_keys[0]],
            'x_10x': features[res_keys[1]],
            'x_20x': features[res_keys[2]],
            'map_5_10': mapping_5x_10x,
            'map_10_20': mapping_10x_20x,
            'label': label,
            'slide_id': slide_id,
            's_cand_6': s_cand,
        }

def collate_mil_multi_res(batch):
    """自定义 collate 函数，因为每个 slide 的 patch 数量不同，无法直接堆叠"""
    # 这个函数通常返回一个列表，或者在 MIL 模型中处理单个 sample
    return batch[0] # 这里假设 batch_size=1，MIL 训练常用设置
