# Glossary

**Antibiogram**: an image of a petri dish culture plate used to test bacterial susceptibility to antibiotics, showing one or more antibiotic disks and their surrounding inhibition halos.

**Antibiotic disk**: a small paper disk impregnated with a specific antibiotic, placed on the bacterial culture; annotated with the antibiotic's acronym as its label and used to train a disk classifier.

**Inhibition halo**: the clear zone surrounding an antibiotic disk where bacterial growth was suppressed; annotated with a single fixed label (`halo`) and used to train a segmentation model, independent of the classifier pipeline.

**Label set**: a saved, ordered list of labels that can be reapplied to a new image's detected regions in raster scan order (left-to-right, top-to-bottom), for antibiogram images that share the same disk layout but differ in halo size.

**Pre-annotation**: an automatic first-pass region proposal (contour detection + `fitEllipse`) run on an image before manual annotation, which the user then adjusts or replaces by hand.

**Raster scan order**: the region ordering convention used for label-set application — regions sorted left-to-right, then top-to-bottom, matching the reading order of a page.
