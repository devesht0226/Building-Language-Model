.PHONY: help build publish run clean

VERSION=0.0.1

.DEFAULT: help
help:
	@echo "make build"
	@echo "       build the container images"
	@echo "make publish"
	@echo "       publish the container images"
	@echo "make clean"
	@echo "       remove local images"


build-base:
	docker build --no-cache -f base.dockerfile -t lm-system/base:latest .

build:
	docker build --no-cache -t registry.webis.de/code-teaching/projects/project-lm-ss25:${VERSION} .

publish:	
	docker login registry.webis.de
	
	docker push registry.webis.de/code-teaching/projects/project-lm-ss25:${VERSION}

clean:
	docker rmi lm-system/base:latest
	docker rmi registry.webis.de/code-teaching/projects/project-lm-ss25:${VERSION}
