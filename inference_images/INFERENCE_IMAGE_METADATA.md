# Inference Image Metadata

## Sample 1 — repository pair `front1.jpeg` / `side1.jpeg`

```yaml
front_image: front1.jpeg
side_image: side1.jpeg
source_type: social_media_self_report
source_url: https://www.reddit.com/r/bodybuilding/comments/1930xx/i_think_i_look_decent_from_the_front_but_shitty/
metadata_inputs:
  height_cm: 175        # approximate
  weight_kg: 75        # approximate
  sex: male
  age_years: null      # not provided
rough_independent_bodyfat:
  value: 14-15
  unit: percent
  basis: source-reported
  warning: Self-reported; actual body fat may be higher or lower.
```

## Sample 2 — repository pair `front2.png` / `side2.png`

```yaml
front_image: front2.png
side_image: side2.png
source_type: public_body_image_gallery_visual_estimate
source_urls:
  front_or_first_source: https://mybodygallery.com/photo/65e4a6f357
  side_or_second_source: https://mybodygallery.com/photo/65e4a6f35a
metadata_inputs:
  height_cm: 170        # approximate
  weight_kg: 87         # approximate
  sex: female
  age_years: null       # not provided 
rough_independent_bodyfat:
  value: 40
  unit: percent
  basis: visual estimate by project team
  warning: This is not a true body-fat label and should only be used for testing output plausibility.
```

## Sample 3 — repository pair `front3.png` / `side3.png`

```yaml
front_image: front3.png
side_image: side3.png
source_type: social_media_community_estimate
source_url: https://www.reddit.com/r/guessmybf/comments/1olabk9/whats_my_bf_24m_510_163_lbs/
metadata_inputs:
  height_cm: 178        # approximate
  weight_kg: 74         # approximate
  sex: male
  age_years: 24
rough_independent_bodyfat:
  value: 15-20
  wider_possible_range: <=15 to ~22
  unit: percent
  basis: social-site/community estimate
  warning: Estimate was taken from the social site and conflicting estimates were noted.
```
