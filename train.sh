CUDA_VISIBLE_DEVICES="0" \
python train.py \
--hiera_path "<set your pretrained hiera path here>" \
--train_image_path "<set your training image dir here>" \
--train_mask_path "<set your training mask dir here>" \
--val_image_path "<set your val image dir here>" \
--val_mask_path "<set your val mask dir here>" \
--save_path "<set your checkpoint saving dir here>" \
--epoch 200 \
--patience 20 \
--optimizer adamw \
--lr 0.001 \
--batch_size 12
