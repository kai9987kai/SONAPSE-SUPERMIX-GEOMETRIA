# Security

Model files are parsed without pickle. GMTR and .pico loaders check magic, version, header size, SHA-256, shapes, offsets and an element budget before allocating. Report issues through GitHub issues on this repository. Do not commit credentials or private datasets.
