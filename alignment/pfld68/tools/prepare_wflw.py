"""将 WFLW 98 点标注转换为 68 点标注。"""
import argparse
import os


WFLW_98_TO_68_INDICES = [
    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32,
    37, 36, 35, 34, 33,
    42, 43, 44, 45, 46,
    51, 52, 53, 54,
    55, 56, 57, 58, 59,
    41, 40, 39, 38, 63, 60,
    47, 48, 49, 50, 69, 72,
    76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87,
    88, 89, 90, 91, 92, 93, 94, 95,
]


def convert_wflw_annotation(input_line):
    parts = input_line.strip().split()
    if len(parts) < 199:
        return None
    landmarks_98 = [float(x) for x in parts[:196]]
    bbox = [float(x) for x in parts[196:200]]
    attributes = [int(x) for x in parts[200:206]]
    img_name = parts[-1]
    landmarks_68 = []
    for idx in WFLW_98_TO_68_INDICES:
        landmarks_68.append(landmarks_98[idx * 2])
        landmarks_68.append(landmarks_98[idx * 2 + 1])
    result = landmarks_68 + bbox + attributes + [img_name]
    return ' '.join(str(x) for x in result)


def main():
    parser = argparse.ArgumentParser(description='Convert WFLW 98pt to 68pt')
    parser.add_argument('--wflw-dir', default='data/WFLW')
    parser.add_argument('--output-dir', default='data/WFLW/annotations_68')
    args = parser.parse_args()

    ann_dir = os.path.join(args.wflw_dir, 'annotations', 'list_98pt_rect_attr_train_test')
    if not os.path.isdir(ann_dir):
        print(f'Annotation dir not found: {ann_dir}')
        print('Download WFLW: https://wywu.github.io/projects/LAB/WFLW.html')
        return

    os.makedirs(args.output_dir, exist_ok=True)
    for split in ['train', 'test']:
        input_file = os.path.join(ann_dir, f'list_98pt_rect_attr_{split}.txt')
        output_file = os.path.join(args.output_dir, f'{split}.txt')
        if not os.path.isfile(input_file):
            continue
        count = 0
        with open(input_file, 'r') as fin, open(output_file, 'w') as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                result = convert_wflw_annotation(line)
                if result:
                    fout.write(result + '\n')
                    count += 1
        print(f'{split}: {count} annotations -> {output_file}')
    print('Done!')


if __name__ == '__main__':
    main()
